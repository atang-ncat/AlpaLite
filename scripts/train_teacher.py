"""Phase 1 CLI: LoRA fine-tune Alpamayo-R1 on indoor driving data.

Usage:

    # Full training
    python scripts/train_teacher.py --config configs/teacher/lora_finetune.yaml

    # 1-step smoke test on a tiny subset, single GPU, no deepspeed
    python scripts/train_teacher.py \
        --config configs/teacher/lora_finetune.yaml \
        --smoke

    # Multi-GPU launch
    torchrun --nproc_per_node=4 scripts/train_teacher.py \
        --config configs/teacher/lora_finetune.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description="AlpaLite Phase 1 teacher trainer")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/teacher/lora_finetune.yaml",
        help="Path to LoRA fine-tuning YAML config.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Smoke mode: 1 train step + 1 eval, batch=1, 1 GPU, no deepspeed, "
            "32 train / 4 val samples. Used to validate gradients flow before a "
            "real launch."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output_dir from the config.",
    )
    parser.add_argument(
        "--no-deepspeed",
        action="store_true",
        help="Disable deepspeed even if enabled in the config.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Truncate training dataset to this many samples (debugging).",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=None,
        help="Truncate validation dataset to this many samples (debugging).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help=(
            "Path to a previously-saved Trainer checkpoint dir "
            "(e.g. checkpoints/teacher/checkpoint-500). When set, training "
            "resumes from that step's optimizer / scheduler / RNG state."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=(
            "Absolute upper bound on global_step. Useful with "
            "--resume-from-checkpoint to do a bounded incremental run "
            "(e.g. resume from step 500 with --max-steps 825 to do ~325 more "
            "optimizer steps before stopping cleanly)."
        ),
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=None,
        help=(
            "Override save_steps from the YAML. Lower values are useful for "
            "short incremental runs so you keep recent checkpoints if you "
            "stop early."
        ),
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help=(
            "Skip training; just run evaluation on the val set. Pair with "
            "--resume-from-checkpoint <path> to load saved adapter weights "
            "(e.g. checkpoints/teacher/checkpoint-825). Forces no DeepSpeed; "
            "the 8.88B bf16 model fits comfortably on a single 48 GB GPU."
        ),
    )
    args = parser.parse_args()

    from alpalite.teacher.lora_trainer import (
        LoRATeacherConfig,
        build_trainer,
        count_trainable_parameters,
    )

    cfg = LoRATeacherConfig.from_yaml(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.no_deepspeed:
        cfg.deepspeed_config = None
    if args.max_train_samples is not None:
        cfg.max_train_samples = args.max_train_samples
    if args.max_val_samples is not None:
        cfg.max_val_samples = args.max_val_samples
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.save_steps is not None:
        cfg.save_steps = args.save_steps

    if args.eval_only:
        # Eval is light enough that single-GPU fits; avoid deepspeed engine
        # init complexity when there's no train() call.
        cfg.deepspeed_config = None
        # max_train_samples=1 keeps the upstream Trainer happy (it requires
        # a non-empty train_dataset even when we never iterate it).
        cfg.max_train_samples = 1
        cfg.dataloader_num_workers = 0
        cfg.save_strategy = "no"
        cfg.eval_strategy = "no"
        cfg.report_to = "none"

    if args.smoke:
        cfg.max_train_samples = cfg.max_train_samples or 32
        cfg.max_val_samples = cfg.max_val_samples or 4
        cfg.per_device_train_batch_size = 1
        cfg.per_device_eval_batch_size = 1
        cfg.gradient_accumulation_steps = 1
        cfg.num_train_epochs = 1
        cfg.max_steps = 1
        cfg.logging_steps = 1
        cfg.save_strategy = "no"
        cfg.eval_strategy = "no"
        cfg.dataloader_num_workers = 0
        cfg.deepspeed_config = None
        cfg.report_to = "none"
        cfg.output_dir = cfg.output_dir + "_smoke"

    print("=" * 70)
    print("AlpaLite Phase 1 — Teacher LoRA fine-tune")
    print("=" * 70)
    print(f"  Config:          {args.config}")
    print(f"  Output:          {cfg.output_dir}")
    print(f"  Model:           {cfg.model_name}")
    print(f"  Train dir:       {cfg.train_dir}")
    print(f"  Val dir:         {cfg.val_dir}")
    print(f"  Pseudo multi-view (dataset): {cfg.pseudo_multiview}")
    print(f"  Smoke:           {args.smoke}")
    print(
        f"  LoRA:            r={cfg.lora_rank}, alpha={cfg.lora_alpha}, "
        f"dropout={cfg.lora_dropout}"
    )
    print(f"  Target modules:  {cfg.lora_target_modules}")
    print(f"  Deepspeed:       {cfg.deepspeed_config}")
    print()

    trainer = build_trainer(cfg)
    counts = count_trainable_parameters(trainer.model)
    print(
        f"  Trainable params: {counts['trainable']:,} / {counts['total']:,} "
        f"({100.0 * counts['trainable'] / counts['total']:.3f}%)"
    )
    print(f"  Train samples:   {len(trainer.train_dataset)}")
    print(f"  Val samples:     {len(trainer.eval_dataset)}")
    if args.resume_from_checkpoint:
        print(f"  Resume from:     {args.resume_from_checkpoint}")
    if cfg.max_steps and cfg.max_steps > 0:
        print(f"  Max steps:       {cfg.max_steps}")
    if args.eval_only:
        print(f"  Mode:            EVAL ONLY")
    print()

    if args.eval_only:
        if args.resume_from_checkpoint:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            adapter_path = (
                Path(args.resume_from_checkpoint) / "adapter_model.safetensors"
            )
            if not adapter_path.exists():
                raise FileNotFoundError(
                    f"No adapter weights at {adapter_path}. "
                    "--resume-from-checkpoint must point to a checkpoint dir "
                    "(not the parent output_dir)."
                )
            adapter_state = load_file(str(adapter_path))
            load_result = set_peft_model_state_dict(trainer.model, adapter_state)
            print(f"Loaded adapter weights from {adapter_path}")
            missing = getattr(load_result, "missing_keys", []) or []
            unexpected = getattr(load_result, "unexpected_keys", []) or []
            base_missing = [k for k in missing if "lora_" in k]
            if base_missing:
                print(f"  WARNING: {len(base_missing)} LoRA keys missing from adapter file")
            if unexpected:
                print(f"  WARNING: {len(unexpected)} unexpected keys in adapter file")
        else:
            print(
                "WARNING: --eval-only without --resume-from-checkpoint — "
                "evaluating base model + RANDOM LoRA adapter (likely meaningless)."
            )

        print("\nRunning evaluation on val set...")
        eval_metrics = trainer.evaluate()
        print("\nEval metrics:")
        print(json.dumps(eval_metrics, indent=2, default=str))
        return 0

    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    metrics = train_result.metrics if hasattr(train_result, "metrics") else {}
    print("\nTraining metrics:")
    print(json.dumps(metrics, indent=2, default=str))

    if cfg.save_strategy != "no":
        trainer.save_model(cfg.output_dir)
        trainer.save_state()

    return 0


if __name__ == "__main__":
    sys.exit(main())
