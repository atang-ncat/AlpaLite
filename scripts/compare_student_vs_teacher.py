"""Side-by-side ADE/FDE: trained student vs cached teacher predictions.

The teacher predictions live in ``val.npz`` (produced by
``generate_teacher_targets.py``), so the teacher side of the comparison
needs zero additional inference. The student is run live from the
specified checkpoint.

Both numbers come from the same ``alpalite.eval.metrics`` so they're
directly comparable.

Usage:

    python scripts/compare_student_vs_teacher.py \\
        --config configs/distillation/distill.yaml \\
        --student-ckpt checkpoints/student_v1/checkpoint-6000 \\
        --teacher-npz checkpoints/teacher_r64_e5_targets/val.npz \\
        --output-json logs/compare_student_v1_ckpt6000_vs_teacher_r64.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from alpalite.distillation.dataset import StudentDataset, student_collate
from alpalite.distillation.student_model import (
    StudentConfig,
    build_student,
    load_student_checkpoint,
)
from alpalite.eval.metrics import (
    aggregate_dataset_metrics,
    compute_sample_metrics,
    format_summary,
)


def _eval_student(
    cfg: StudentConfig,
    val_ds: StudentDataset,
    checkpoint_dir: Path,
    device: str,
    batch_size: int,
) -> tuple[dict[str, dict[str, float]], float]:
    model = build_student(cfg).to(device)
    state = torch.load(checkpoint_dir / "model.pt", map_location=device)
    missing, unexpected = load_student_checkpoint(model, state, strict=True)
    if missing or unexpected:
        print(f"  load_state_dict — missing={missing}, unexpected={unexpected}")
    model.eval()

    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=student_collate,
        drop_last=False,
    )

    per_sample: list[dict[str, float]] = []
    dt = float(val_ds.dt)
    horizons_s = (1.0, 2.0, 3.0)
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            ego_hist_xyz = batch["ego_history_xyz"].to(device, non_blocking=True)
            ego_hist_rot = batch["ego_history_rot"].to(device, non_blocking=True)
            gt_future = batch["ego_future_xyz"]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    image=image,
                    ego_history_xyz=ego_hist_xyz,
                    ego_history_rot=ego_hist_rot,
                )
            pred = out["pred_xyz"].detach().float().cpu()
            for b in range(pred.shape[0]):
                per_sample.append(
                    compute_sample_metrics(
                        pred[b], gt_future[b], horizons_s=horizons_s, dt=dt
                    )
                )
    elapsed = time.time() - t0
    return aggregate_dataset_metrics(per_sample), elapsed


def _eval_teacher_from_cache(
    val_ds: StudentDataset, teacher_npz: Path
) -> tuple[dict[str, dict[str, float]], float]:
    """Compute ADE/FDE on the cached teacher predictions without re-running inference."""
    cache = np.load(teacher_npz)
    cache_indices = cache["indices"]
    cache_pred_xyz = cache["pred_xyz"]  # (N, K, T, 3)
    idx_to_row = {int(i): r for r, i in enumerate(cache_indices)}

    dt = float(val_ds.dt)
    horizons_s = (1.0, 2.0, 3.0)
    per_sample: list[dict[str, float]] = []
    t0 = time.time()
    n_missing = 0
    for i in range(len(val_ds)):
        if i not in idx_to_row:
            n_missing += 1
            continue
        teacher_pred = torch.from_numpy(cache_pred_xyz[idx_to_row[i]])  # (K, T, 3)
        sample = val_ds[i]
        gt_future = sample["ego_future_xyz"]
        per_sample.append(
            compute_sample_metrics(teacher_pred, gt_future, horizons_s=horizons_s, dt=dt)
        )
    elapsed = time.time() - t0
    if n_missing:
        print(f"  warning: {n_missing} val samples missing teacher predictions")
    return aggregate_dataset_metrics(per_sample), elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/distillation/distill.yaml")
    parser.add_argument("--student-ckpt", required=True)
    parser.add_argument(
        "--teacher-npz",
        default="checkpoints/teacher_r64_e5_targets/val.npz",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    device = f"cuda:{args.gpu}"

    cfg = StudentConfig.from_yaml(args.config)
    val_ds = StudentDataset(
        cfg.val_dir,
        image_size=cfg.image_size if hasattr(cfg, "image_size") else 224,
        history_num_steps=cfg.history_num_steps,
        teacher_targets_npz=None,
    )

    print("=" * 78)
    print("Student vs Teacher — ADE/FDE on val (meters, full and per-horizon)")
    print("=" * 78)
    print(f"  Val samples:   {len(val_ds)}")
    print(f"  Student ckpt:  {args.student_ckpt}")
    print(f"  Teacher cache: {args.teacher_npz}")
    print()

    print("--- TEACHER (cached predictions, LoRA r64 e5 ckpt-2400) ---")
    teacher_agg, teacher_elapsed = _eval_teacher_from_cache(
        val_ds, Path(args.teacher_npz)
    )
    print(f"  computed in {teacher_elapsed:.1f}s")
    print(format_summary(teacher_agg))
    print()

    print("--- STUDENT (live inference) ---")
    student_agg, student_elapsed = _eval_student(
        cfg, val_ds, Path(args.student_ckpt), device, args.batch_size
    )
    print(f"  computed in {student_elapsed:.1f}s")
    print(format_summary(student_agg))
    print()

    print("=" * 78)
    print("DIFF (student - teacher, negative = student better)")
    print("=" * 78)
    print(f"{'metric':<24} {'teacher':>10} {'student':>10} {'diff':>10} {'rel':>8}")
    print("-" * 70)
    suffixes = ["h1.0s", "h2.0s", "h3.0s", "full"]
    for prefix in ["min_ade_", "mean_ade_", "min_fde_", "mean_fde_"]:
        for sfx in suffixes:
            key = f"{prefix}{sfx}"
            t = teacher_agg.get(key, {}).get("mean", float("nan"))
            s = student_agg.get(key, {}).get("mean", float("nan"))
            if t == 0 or np.isnan(t) or np.isnan(s):
                rel = float("nan")
            else:
                rel = (s - t) / t * 100.0
            print(f"{key:<24} {t:>10.4f} {s:>10.4f} {s - t:>+10.4f} {rel:>+7.1f}%")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(
                {
                    "student_checkpoint": args.student_ckpt,
                    "teacher_cache": str(args.teacher_npz),
                    "n_val_samples": len(val_ds),
                    "teacher_aggregated": teacher_agg,
                    "student_aggregated": student_agg,
                },
                f,
                indent=2,
            )
        print(f"\nWrote comparison to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
