"""Student-side ADE/FDE evaluation, mirror of `scripts/evaluate_teacher.py`.

Reuses ``alpalite.eval.metrics`` so the numbers are directly comparable to
the teacher / baseline JSONs already in ``logs/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from alpalite.distillation.dataset import StudentDataset, student_collate
from alpalite.distillation.student_model import (
    AlpaLiteStudent,
    StudentConfig,
    build_student,
)
from alpalite.eval.metrics import (
    aggregate_dataset_metrics,
    compute_sample_metrics,
    format_summary,
)


def load_student_from_checkpoint(
    cfg: StudentConfig, checkpoint_dir: str | Path, device: str
) -> AlpaLiteStudent:
    """Build a student from cfg and load saved weights."""
    from alpalite.distillation.student_model import load_student_checkpoint

    model = build_student(cfg)
    state = torch.load(Path(checkpoint_dir) / "model.pt", map_location=device)
    load_student_checkpoint(model, state, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def evaluate_student(
    cfg: StudentConfig,
    checkpoint_dir: str | Path | None,
    device: str = "cuda:0",
    max_samples: int | None = 200,
    batch_size: int = 16,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run the student over val and compute ADE/FDE.

    Args:
        cfg: parsed StudentConfig.
        checkpoint_dir: a saved student checkpoint dir
            (e.g. ``checkpoints/student_v1/checkpoint-3000``). If None, the
            untrained model from ``build_student`` is used — useful only as
            a "what does random init look like?" baseline.
        device: cuda device string.
        max_samples: cap on val samples (None = full split).
        batch_size: eval batch size.
        output_json: optional path to dump per-sample + aggregated JSON
            in the same schema as `scripts/evaluate_teacher.py`.

    Returns:
        dict with keys 'aggregated' (per-metric stats) and 'per_sample'.
    """
    if checkpoint_dir is not None:
        model = load_student_from_checkpoint(cfg, checkpoint_dir, device)
    else:
        model = build_student(cfg).to(device).eval()

    val_ds = StudentDataset(
        cfg.val_dir,
        image_size=cfg.image_size,
        history_num_steps=cfg.history_num_steps,
        teacher_targets_npz=None,
        max_samples=max_samples,
    )
    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.dataloader_num_workers,
        pin_memory=cfg.dataloader_pin_memory,
        collate_fn=student_collate,
        drop_last=False,
    )
    dt = float(val_ds.dt)
    horizons_s = (1.0, 2.0, 3.0)

    print(f"  val samples to evaluate: {len(val_ds)}")
    print(f"  batch size:              {batch_size}\n")

    per_sample: list[dict[str, float]] = []
    t0 = time.time()
    for bi, batch in enumerate(loader):
        image = batch["image"].to(device, non_blocking=True)
        ego_hist_xyz = batch["ego_history_xyz"].to(device, non_blocking=True)
        ego_hist_rot = batch["ego_history_rot"].to(device, non_blocking=True)
        gt_future = batch["ego_future_xyz"]   # CPU

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
            out = model(
                image=image,
                ego_history_xyz=ego_hist_xyz,
                ego_history_rot=ego_hist_rot,
            )
        pred = out["pred_xyz"].detach().float().cpu()   # (B, K, T, 3)

        for b in range(pred.shape[0]):
            per_sample.append(
                compute_sample_metrics(pred[b], gt_future[b], horizons_s=horizons_s, dt=dt)
            )

        if (bi + 1) % 5 == 0 or (bi + 1) == len(loader):
            rate = (bi + 1) * batch_size / max(time.time() - t0, 1e-6)
            print(f"  batch {bi + 1}/{len(loader)}  {rate:.1f} samples/s")

    aggregated = aggregate_dataset_metrics(per_sample)
    summary = format_summary(aggregated, horizons_s=horizons_s)
    print("\n" + "=" * 70)
    print("STUDENT RESULTS")
    print("=" * 70)
    print(summary)
    print(f"\nEvaluated {len(per_sample)} samples in "
          f"{(time.time() - t0) / 60:.1f} min.")

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(checkpoint_dir) if checkpoint_dir else None,
            "config_path": None,
            "val_dir": cfg.val_dir,
            "n_samples_attempted": len(val_ds),
            "n_samples_succeeded": len(per_sample),
            "num_candidates": cfg.num_queries,
            "dt": dt,
            "horizons_s": list(horizons_s),
            "aggregated": aggregated,
            "per_sample": per_sample,
        }
        with out_path.open("w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nFull results saved to {out_path}")

    return {"aggregated": aggregated, "per_sample": per_sample}
