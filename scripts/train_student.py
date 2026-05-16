"""Phase 2 — train the AlpaLite student via offline distillation from the
LoRA-adapted Alpamayo-R1 teacher.

Usage:

    # 1-step smoke (no teacher targets needed; verifies the pipeline)
    python scripts/train_student.py \\
        --config configs/distillation/distill.yaml \\
        --smoke

    # Real run (assumes train.npz / val.npz already exist under
    # cfg.dataset.teacher_targets_dir; see scripts/generate_teacher_targets.py)
    python scripts/train_student.py --config configs/distillation/distill.yaml

    # Resume from a saved student checkpoint
    python scripts/train_student.py --config configs/distillation/distill.yaml \\
        --resume-from-checkpoint checkpoints/student_v1/checkpoint-1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the AlpaLite student.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/distillation/distill.yaml",
        help="Path to the distillation YAML.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="CUDA device index.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Run 1 training step + 1 mini-eval (5 val samples) to verify the "
            "pipeline. Forces tiny dataloaders and skips teacher targets."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Hard cap on optimizer steps (overrides cfg.num_train_epochs).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Student checkpoint dir produced by a prior run.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; student training needs a GPU.")
    if args.gpu >= torch.cuda.device_count():
        raise RuntimeError(
            f"--gpu {args.gpu} but only {torch.cuda.device_count()} CUDA devices visible"
        )
    device = f"cuda:{args.gpu}"

    from alpalite.distillation.distill_trainer import (
        StudentTrainer,
        build_datasets,
    )
    from alpalite.distillation.student_model import StudentConfig, build_student

    cfg = StudentConfig.from_yaml(args.config)
    print("=" * 70)
    print("AlpaLite Phase 2 — Student Training")
    print("=" * 70)
    print(f"  Config:          {args.config}")
    print(f"  Output dir:      {cfg.output_dir}")
    print(f"  Device:          {device}")
    print(f"  Vision:          {cfg.vision_backbone} (frozen={cfg.vision_freeze})")
    print(f"  d_model={cfg.d_model}  fusion_layers={cfg.fusion_num_layers}  "
          f"queries={cfg.num_queries}")
    print(f"  T_hist={cfg.history_num_steps}  T_future={cfg.traj_num_future_steps}")
    print(f"  bs={cfg.per_device_train_batch_size}  "
          f"accum={cfg.gradient_accumulation_steps}  "
          f"lr={cfg.learning_rate}  epochs={cfg.num_train_epochs}")

    if args.smoke:
        # Override config for a one-step smoke run: trivially small loaders,
        # no teacher targets (we want this to work before targets exist),
        # frequent logging.
        cfg.dataloader_num_workers = 0
        cfg.eval_steps = 1
        cfg.save_steps = 10**9
        cfg.logging_steps = 1
        cfg.per_device_train_batch_size = 2
        cfg.per_device_eval_batch_size = 2
        max_steps = 1
        print("  ** SMOKE MODE ** 1 train step, 1 mini-eval, no checkpoint save.")
    else:
        max_steps = args.max_steps

    model = build_student(cfg)
    print(f"  Model:           {model.num_total_parameters() / 1e6:6.2f} M total, "
          f"{model.num_trainable_parameters() / 1e6:6.2f} M trainable")

    train_ds, val_ds = build_datasets(cfg)
    if args.smoke:
        # truncate datasets to the bare minimum
        from torch.utils.data import Subset

        train_ds = Subset(train_ds, list(range(4)))
        val_ds = Subset(val_ds, list(range(5)))
        # Recover the .dt attribute the trainer reads via val_ds; Subset hides it.
        type(val_ds).dt = property(lambda self: self.dataset.dt)

    print(f"  Train samples:   {len(train_ds)}")
    print(f"  Val samples:     {len(val_ds)}")
    print()

    trainer = StudentTrainer(cfg, model, train_ds, val_ds, device=device)
    if args.resume_from_checkpoint:
        print(f"Resuming from {args.resume_from_checkpoint}")
        trainer.load_checkpoint(args.resume_from_checkpoint)
        print(f"  resumed at global_step={trainer.global_step}")

    trainer.train(max_steps=max_steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
