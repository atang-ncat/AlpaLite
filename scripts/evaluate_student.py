"""Phase 2 — evaluate a trained AlpaLite student (ADE/FDE) on the val set.

Numbers are computed with the same `alpalite.eval.metrics` used for the
teacher in `scripts/evaluate_teacher.py`, so they're directly comparable
to the baseline JSONs already in `logs/`.

Usage:

    # Untrained-init smoke (sanity-checks the eval pipeline)
    python scripts/evaluate_student.py \\
        --config configs/distillation/distill.yaml \\
        --max-samples 20

    # Trained student
    python scripts/evaluate_student.py \\
        --config configs/distillation/distill.yaml \\
        --checkpoint checkpoints/student_v1/checkpoint-5000 \\
        --max-samples 200 \\
        --output-json logs/eval_student_v1_ckpt5000_ade_fde.json
"""

from __future__ import annotations

import argparse
import sys

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate AlpaLite student (ADE/FDE).")
    parser.add_argument("--config", default="configs/distillation/distill.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Student checkpoint dir (e.g. checkpoints/student_v1/checkpoint-3000). "
        "Omit to eval an untrained student (random init) — only useful as a smoke.",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    if args.gpu >= torch.cuda.device_count():
        raise RuntimeError(
            f"--gpu {args.gpu} but only {torch.cuda.device_count()} CUDA devices visible"
        )
    device = f"cuda:{args.gpu}"

    from alpalite.distillation.evaluate import evaluate_student
    from alpalite.distillation.student_model import StudentConfig

    cfg = StudentConfig.from_yaml(args.config)
    print("=" * 70)
    print("AlpaLite Phase 2 — Student ADE/FDE Evaluation")
    print("=" * 70)
    print(f"  Config:     {args.config}")
    print(f"  Checkpoint: {args.checkpoint or '(untrained init)'}")
    print(f"  Val dir:    {cfg.val_dir}")
    print(f"  Device:     {device}")
    print(f"  Max samples:{args.max_samples}")
    print(f"  Candidates: {cfg.num_queries}")
    print()

    evaluate_student(
        cfg=cfg,
        checkpoint_dir=args.checkpoint,
        device=device,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
