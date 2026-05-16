"""Phase 2 prep: cache teacher-predicted trajectories per dataset sample.

For each sample in a split (e.g. ``alpalite-dataset/indoor_driving/train``),
runs the LoRA-adapted Alpamayo-R1 teacher's
``sample_trajectories_from_data_with_vlm_rollout`` and writes the resulting
(K, T, 3) trajectory to a per-shard ``.npz``. Shards can be combined later
into the single ``train.npz`` / ``val.npz`` that
``alpalite.distillation.dataset.StudentDataset`` reads.

Usage:

    # Single-GPU sanity run on first 10 val samples
    python scripts/generate_teacher_targets.py \\
        --config configs/distillation/distill.yaml \\
        --split val \\
        --gpu 0 \\
        --max-samples 10 \\
        --output checkpoints/teacher_r64_e5_targets/val.shard0_of_1.npz

    # Full train run sharded across 4 GPUs (in 4 terminals or via tmux)
    for i in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$i python scripts/generate_teacher_targets.py \\
        --config configs/distillation/distill.yaml \\
        --split train \\
        --gpu 0 \\
        --shard-index $i --shard-count 4 \\
        --output checkpoints/teacher_r64_e5_targets/train.shard${i}_of_4.npz &
    done

    # Then merge:
    python scripts/generate_teacher_targets.py \\
        --merge checkpoints/teacher_r64_e5_targets/train.shard*_of_4.npz \\
        --output checkpoints/teacher_r64_e5_targets/train.npz

Output ``.npz`` layout:

    indices  : int64  (M,)               StudentDataset sample indices
    pred_xyz : float32 (M, K, T, 3)      teacher trajectories
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

_UPSTREAM = Path(__file__).resolve().parents[1] / "alpamayo-upstream"
if _UPSTREAM.is_dir() and str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))


def _resolve_model_dir(name_or_path: str) -> str:
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(name_or_path)


def _shard_indices(n_total: int, shard_index: int, shard_count: int, stride: int) -> list[int]:
    """Return sample indices (into the StudentDataset) for this shard.

    Strided over the dataset, then partitioned across shards. Shard
    boundaries are interleaved (round-robin) so workers see similar
    scene distributions even if you stop one early.
    """
    if stride < 1:
        raise ValueError(f"stride must be >=1, got {stride}")
    all_indices = list(range(0, n_total, stride))
    return [i for k, i in enumerate(all_indices) if k % shard_count == shard_index]


def _to_device(obj: Any, device: str) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


def _build_teacher(
    teacher_cfg_path: str, teacher_checkpoint: str, device: str
) -> tuple[Any, Any]:
    """Same loader path as scripts/evaluate_teacher.py: AlpamayoR1 + PEFT adapter."""
    import alpamayo_r1.models.alpamayo_r1  # noqa: F401
    from alpamayo_r1 import helper
    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from peft import LoraConfig, PeftConfig, PeftModel

    from alpalite.teacher.lora_trainer import (
        LoRATeacherConfig,
        _cast_ego_traj_kwargs_to_fp32,
    )

    teacher_cfg = LoRATeacherConfig.from_yaml(teacher_cfg_path)
    ckpt_dir = _resolve_model_dir(teacher_cfg.model_name)
    print(f"  Loading AlpamayoR1 base from {ckpt_dir} ...")
    t0 = time.time()
    base = AlpamayoR1.from_pretrained(ckpt_dir, dtype=torch.bfloat16)
    print(f"    base loaded ({time.time() - t0:.1f}s)")

    base.register_forward_pre_hook(_cast_ego_traj_kwargs_to_fp32, with_kwargs=True)

    adapter_cfg = PeftConfig.from_pretrained(teacher_checkpoint)
    if not isinstance(adapter_cfg, LoraConfig):
        raise RuntimeError(
            f"Expected LoraConfig at {teacher_checkpoint}, got {type(adapter_cfg).__name__}"
        )
    # Restrict to VLM subtree to avoid no-op adapters on the expert tower.
    adapter_cfg.target_modules = (
        r"vlm\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    )

    print(f"  Loading adapter {teacher_checkpoint} ...")
    t0 = time.time()
    model = PeftModel.from_pretrained(
        base, str(teacher_checkpoint), is_trainable=False, config=adapter_cfg
    )
    print(f"    adapter applied ({time.time() - t0:.1f}s)")

    model = model.to(device).eval()
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    processor = helper.get_processor(inner.tokenizer)
    return model, (inner.config, teacher_cfg)


def _build_teacher_dataset(
    split_dir: str, model_config: Any, teacher_cfg: Any, max_samples: int | None
):
    """The teacher needs the full Alpamayo-style sample (pseudo_multiview,
    tokenized_data, etc.) — so reuse IndoorDrivingDataset, not StudentDataset.
    """
    from alpalite.data.dataset import IndoorDrivingDataset

    vla_preprocess_args = {
        "_target_": "alpamayo_r1.processor.qwen_processor.get_preprocess_data_fn_from_model_config",
        "components_order": ["image", "traj_history", "prompt", "traj_future"],
        "components_prompt": ["traj_future"],
        "label_components": ["traj_future"],
        "generation_mode": True,
    }
    return IndoorDrivingDataset(
        split_dir,
        model_config=model_config,
        vla_preprocess_args=vla_preprocess_args,
        max_samples=max_samples,
        pseudo_multiview=teacher_cfg.pseudo_multiview,
    )


def cmd_generate(args: argparse.Namespace) -> int:
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    dataset_cfg = cfg["dataset"]
    teacher_cfg = cfg["teacher"]

    split_dir = dataset_cfg["train_dir"] if args.split == "train" else dataset_cfg["val_dir"]
    stride = int(dataset_cfg.get("teacher_targets_stride", 1))

    device = f"cuda:{args.gpu}"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    if args.gpu >= torch.cuda.device_count():
        raise RuntimeError(
            f"--gpu {args.gpu} but only {torch.cuda.device_count()} CUDA devices visible"
        )

    print("=" * 70)
    print(f"Generating teacher targets for split={args.split}")
    print(f"  split_dir:     {split_dir}")
    print(f"  device:        {device}")
    print(f"  stride:        {stride}")
    print(f"  shard:         {args.shard_index} / {args.shard_count}")
    print(f"  teacher cfg:   {teacher_cfg['config']}")
    print(f"  teacher ckpt:  {teacher_cfg['checkpoint']}")
    print(f"  output:        {args.output}")
    print("=" * 70)

    model, (model_config, teacher_lora_cfg) = _build_teacher(
        teacher_cfg["config"], teacher_cfg["checkpoint"], device
    )

    ds = _build_teacher_dataset(split_dir, model_config, teacher_lora_cfg, args.max_samples)
    n_total = len(ds)
    indices = _shard_indices(n_total, args.shard_index, args.shard_count, stride)
    if args.max_samples is not None:
        indices = indices[: args.max_samples]
    print(f"  n_total samples in split: {n_total}")
    print(f"  this shard processes:     {len(indices)} samples")

    from alpamayo_r1.processor.qwen_processor import collate_fn_from_model_config

    collate = partial(collate_fn_from_model_config, model_config=model_config)

    K = int(teacher_cfg.get("num_candidates", 6))
    top_p = float(teacher_cfg.get("top_p", 0.98))
    temperature = float(teacher_cfg.get("temperature", 0.6))
    max_gen = int(teacher_cfg.get("max_generation_length", 256))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept_indices: list[int] = []
    kept_traj: list[np.ndarray] = []
    t0 = time.time()
    for n_done, sample_idx in enumerate(indices):
        sample = ds[sample_idx]
        batch = collate([sample])
        batch = _to_device(batch, device)
        torch.cuda.manual_seed_all(int(teacher_cfg.get("seed", 42)) + sample_idx)

        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred_xyz, _ = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=batch,
                    top_p=top_p,
                    temperature=temperature,
                    num_traj_samples=K,
                    num_traj_sets=1,
                    max_generation_length=max_gen,
                )
        except Exception as e:
            print(f"  [{n_done + 1}/{len(indices)}] idx={sample_idx} FAILED: {e!r}")
            continue

        # pred_xyz: (B=1, num_sets=1, K, T, 3) -> (K, T, 3)
        traj = pred_xyz[0, 0].detach().cpu().float().numpy()
        if not np.isfinite(traj).all():
            print(f"  [{n_done + 1}/{len(indices)}] idx={sample_idx} NaN/Inf, skipping")
            continue

        kept_indices.append(int(sample_idx))
        kept_traj.append(traj)

        elapsed = time.time() - t0
        rate = (n_done + 1) / max(elapsed, 1e-6)
        eta = (len(indices) - (n_done + 1)) / max(rate, 1e-6)
        if (n_done + 1) % 10 == 0 or n_done + 1 == len(indices):
            print(
                f"  [{n_done + 1:>5}/{len(indices)}] idx={sample_idx:>6}  "
                f"rate={rate:.3f}/s  ETA={eta / 3600:.1f} h"
            )

        # Periodic checkpointing in case the run gets interrupted.
        if args.checkpoint_every > 0 and (n_done + 1) % args.checkpoint_every == 0:
            _save_npz(out_path, kept_indices, kept_traj)

    _save_npz(out_path, kept_indices, kept_traj)
    print(f"\nWrote {len(kept_indices)} trajectories to {out_path} "
          f"in {(time.time() - t0) / 60:.1f} min.")
    return 0


def _save_npz(path: Path, indices: list[int], traj: list[np.ndarray]) -> None:
    if not indices:
        np.savez(path, indices=np.zeros((0,), dtype=np.int64),
                 pred_xyz=np.zeros((0,), dtype=np.float32))
        return
    arr = np.stack(traj, axis=0)
    np.savez(path, indices=np.asarray(indices, dtype=np.int64), pred_xyz=arr.astype(np.float32))


def cmd_merge(args: argparse.Namespace) -> int:
    paths = []
    for pat in args.merge:
        paths.extend(sorted(glob.glob(pat)))
    if not paths:
        print(f"No files matched: {args.merge}")
        return 1
    print(f"Merging {len(paths)} shards -> {args.output}")
    all_idx: list[np.ndarray] = []
    all_traj: list[np.ndarray] = []
    for p in paths:
        d = np.load(p)
        if d["indices"].size == 0:
            continue
        all_idx.append(d["indices"])
        all_traj.append(d["pred_xyz"])
        print(f"  {p}: {d['indices'].size} trajectories")
    if not all_idx:
        print("All shards empty.")
        return 1
    idx = np.concatenate(all_idx, axis=0)
    pred = np.concatenate(all_traj, axis=0)
    order = np.argsort(idx, kind="stable")
    idx = idx[order]
    pred = pred[order]
    # Deduplicate (in case of overlap between shards).
    uniq_idx, first = np.unique(idx, return_index=True)
    pred = pred[first]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, indices=uniq_idx.astype(np.int64), pred_xyz=pred.astype(np.float32))
    print(f"Wrote {uniq_idx.size} unique trajectories to {out_path}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate teacher trajectory targets.")
    parser.add_argument("--config", default="configs/distillation/distill.yaml")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=200,
        help="Write the .npz every N successful samples (0 to disable mid-run saves).",
    )
    parser.add_argument("--output", type=str, default=None,
                        help="Output .npz path. Required for --split mode and --merge mode.")
    parser.add_argument(
        "--merge",
        nargs="+",
        default=None,
        help="Glob(s) of shard .npz files to merge into --output. Mutually exclusive with --split.",
    )
    args = parser.parse_args()

    if args.output is None:
        parser.error("--output is required")

    if args.merge is not None:
        return cmd_merge(args)
    return cmd_generate(args)


if __name__ == "__main__":
    sys.exit(main())
