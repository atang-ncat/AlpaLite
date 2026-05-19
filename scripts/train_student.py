"""Phase 2 — train the AlpaLite student via offline distillation from the
LoRA-adapted Alpamayo-R1 teacher.

Usage:

    # 1-step single-GPU smoke (no teacher targets needed)
    python scripts/train_student.py \\
        --config configs/distillation/distill.yaml \\
        --smoke

    # Single-GPU full training
    python scripts/train_student.py --config configs/distillation/distill.yaml

    # Multi-GPU DDP (preferred):
    torchrun --standalone --nproc_per_node=4 \\
        scripts/train_student.py --config configs/distillation/distill.yaml

    # Resume from a saved student checkpoint
    python scripts/train_student.py --config configs/distillation/distill.yaml \\
        --resume-from-checkpoint checkpoints/student_v1/checkpoint-1000
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist


def _init_distributed() -> tuple[bool, int, int, int]:
    """Initialize torch.distributed if launched via torchrun.

    Returns ``(is_ddp, rank, world_size, local_rank)``.
    """
    is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if not is_ddp:
        return False, 0, 1, 0

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return True, rank, world_size, local_rank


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
        help="CUDA device index (ignored when launched via torchrun).",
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

    is_ddp, rank, world_size, local_rank = _init_distributed()
    if is_ddp:
        device = f"cuda:{local_rank}"
    else:
        if args.gpu >= torch.cuda.device_count():
            raise RuntimeError(
                f"--gpu {args.gpu} but only {torch.cuda.device_count()} CUDA devices visible"
            )
        device = f"cuda:{args.gpu}"

    is_main = rank == 0

    from alpalite.distillation.distill_trainer import (
        StudentTrainer,
        build_datasets,
    )
    from alpalite.distillation.student_model import StudentConfig, build_student

    cfg = StudentConfig.from_yaml(args.config)
    if is_main:
        print("=" * 70)
        print("AlpaLite Phase 2 — Student Training")
        print("=" * 70)
        print(f"  Config:          {args.config}")
        print(f"  Output dir:      {cfg.output_dir}")
        print(f"  Device:          {device}  (DDP={is_ddp}, world_size={world_size})")
        print(f"  Vision:          {cfg.vision_backbone} (frozen={cfg.vision_freeze})")
        print(f"  d_model={cfg.d_model}  fusion_layers={cfg.fusion_num_layers}  "
              f"queries={cfg.num_queries}")
        print(f"  T_hist={cfg.history_num_steps}  T_future={cfg.traj_num_future_steps}")
        print(f"  per_device_bs={cfg.per_device_train_batch_size}  "
              f"accum={cfg.gradient_accumulation_steps}  "
              f"lr={cfg.learning_rate}  epochs={cfg.num_train_epochs}")

    if args.smoke:
        cfg.dataloader_num_workers = 0
        cfg.eval_steps = 1
        cfg.save_steps = 10**9
        cfg.logging_steps = 1
        cfg.per_device_train_batch_size = 2
        cfg.per_device_eval_batch_size = 2
        max_steps = 1
        if is_main:
            print("  ** SMOKE MODE ** 1 train step, 1 mini-eval, no checkpoint save.")
    else:
        max_steps = args.max_steps

    model = build_student(cfg)
    if is_main:
        print(f"  Model:           {model.num_total_parameters() / 1e6:6.2f} M total, "
              f"{model.num_trainable_parameters() / 1e6:6.2f} M trainable")

    train_ds, val_ds = build_datasets(cfg)
    if args.smoke:
        from torch.utils.data import Subset

        train_ds = Subset(train_ds, list(range(4)))
        val_ds = Subset(val_ds, list(range(5)))
        type(val_ds).dt = property(lambda self: self.dataset.dt)

    if is_main:
        print(f"  Train samples:   {len(train_ds)}")
        print(f"  Val samples:     {len(val_ds)}")
        print()

    trainer = StudentTrainer(cfg, model, train_ds, val_ds, device=device)
    if args.resume_from_checkpoint:
        if is_main:
            print(f"Resuming from {args.resume_from_checkpoint}")
        trainer.load_checkpoint(args.resume_from_checkpoint)
        if is_main:
            print(f"  resumed at global_step={trainer.global_step}")

    trainer.train(max_steps=max_steps)

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
