"""Phase 1g: Evaluate fine-tuned Alpamayo-R1 teacher with ADE/FDE metrics.

Runs trajectory inference (not just per-token cross-entropy loss) on the val
set, decodes K=6 candidate trajectories per sample via the upstream
``AlpamayoR1.sample_trajectories_from_data_with_vlm_rollout`` rollout, then
computes ADE/FDE at multiple horizons. This is the real "is the teacher any
good?" test — eval-loss in trajectory-token cross-entropy units is hard to
interpret, but ADE/FDE in meters tells us directly how far off the predicted
ego trajectory drifts from the demonstrated one.

Usage:

    # Quick smoke (10 samples, 2 candidates) — validates the pipeline
    python scripts/evaluate_teacher.py \\
        --checkpoint checkpoints/teacher/checkpoint-500 \\
        --max-samples 10 --num-candidates 2

    # Full eval (200 val samples, 6 candidates, ~45 min on one GPU)
    python scripts/evaluate_teacher.py \\
        --checkpoint checkpoints/teacher/checkpoint-500 \\
        --output-json logs/eval_ade_fde_checkpoint500.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

# Upstream `finetune/` package isn't on the install path; add it here so the
# alpamayo_r1.* imports below resolve consistently with our training code.
_UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "alpamayo-upstream"
if _UPSTREAM_ROOT.is_dir() and str(_UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM_ROOT))


def _resolve_model_dir(model_name_or_path: str) -> str:
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    from huggingface_hub import snapshot_download
    return snapshot_download(model_name_or_path)


def build_inference_model(
    model_name: str,
    adapter_path: str | None,
    device: str,
) -> tuple[Any, Any]:
    """Load full AlpamayoR1 + apply LoRA adapter for inference.

    Adapter loading uses ``PeftModel.from_pretrained`` (the canonical PEFT
    API): it reads ``adapter_config.json`` to discover ``target_modules`` and
    LoRA hparams, installs adapters into the base model at the matching
    modules, and loads ``adapter_model.safetensors`` with correct key
    renaming. This is robust to PEFT version changes that historically
    broke manual ``set_peft_model_state_dict`` plumbing.

    Module-path parity with training is preserved: the saved adapter records
    ``base_model_class: TrainableReasoningVLA``, whose ``self.vlm`` lives at
    the same path as ``AlpamayoR1.vlm`` (both inherit from ``ReasoningVLA``).
    So adapter keys ``base_model.model.vlm.model.language_model.layers.N.<proj>``
    bind cleanly to the AlpamayoR1 base used here, which additionally
    provides the diffusion-expert rollout
    (``sample_trajectories_from_data_with_vlm_rollout``).

    The fp32-cast forward pre-hook used at training is registered here too;
    inference reaches the same trajectory tokenizer paths so any future
    Cholesky-on-bf16 branch is pre-empted.

    Returns:
        (model, processor) — model is on `device` in bf16, eval mode.
    """
    import alpamayo_r1.models.alpamayo_r1  # noqa: F401  (model_type registration)
    from alpamayo_r1 import helper
    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from peft import LoraConfig, PeftConfig, PeftModel

    from alpalite.teacher.lora_trainer import _cast_ego_traj_kwargs_to_fp32

    ckpt_dir = _resolve_model_dir(model_name)
    print(f"  Loading AlpamayoR1 from {ckpt_dir}...")
    t0 = time.time()
    model = AlpamayoR1.from_pretrained(ckpt_dir, dtype=torch.bfloat16)
    print(f"    base model loaded ({time.time() - t0:.1f}s)")

    model.register_forward_pre_hook(_cast_ego_traj_kwargs_to_fp32, with_kwargs=True)

    if adapter_path is None:
        print("  No --checkpoint given: evaluating zero-shot base Alpamayo (no LoRA).")
        model = model.to(device)
        model.eval()
        processor = helper.get_processor(model.tokenizer)
        print(f"  Inference model ready on {device}.\n")
        return model, processor

    adapter_file = Path(adapter_path) / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(
            f"No adapter at {adapter_file}. --checkpoint should point to a "
            "saved checkpoint dir (e.g. checkpoints/teacher/checkpoint-500) "
            "or the trainer output dir containing the final adapter."
        )

    # Training wraps `TrainableReasoningVLA`, which has only `self.vlm` (no
    # diffusion expert). Inference here uses `AlpamayoR1`, which adds an
    # `expert` tower whose Qwen-style submodules share q_proj/k_proj/... names
    # with the VLM. Loading the adapter with the saved `target_modules`
    # (suffix list) would therefore also install fresh adapters on `expert.*`
    # — wasteful and triggers a spurious "missing keys" warning. We override
    # `target_modules` with a regex restricted to the `vlm.` subtree so the
    # set of installed adapters exactly matches the saved set.
    base_cfg = PeftConfig.from_pretrained(str(adapter_path))
    if not isinstance(base_cfg, LoraConfig):
        raise RuntimeError(f"Expected LoraConfig at {adapter_path}, got {type(base_cfg).__name__}")
    vlm_only_target_re = (
        r"vlm\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    )
    base_cfg.target_modules = vlm_only_target_re

    print(f"  Loading adapter weights from {adapter_path} via PeftModel.from_pretrained...")
    t0 = time.time()
    model = PeftModel.from_pretrained(
        model, str(adapter_path), is_trainable=False, config=base_cfg
    )
    print(f"    adapter applied ({time.time() - t0:.1f}s)")

    # Sanity check: confirm adapter weights are actually populated.
    # lora_A is initialized random non-zero; lora_B is zero-init in vanilla
    # LoRA. After loading a trained adapter, both halves should carry
    # non-zero values for every targeted module. We expect ~1.0 non-zero
    # fraction — anything materially below that means saved weights didn't
    # bind to expected module paths.
    lora_params = [
        (n, p) for n, p in model.named_parameters() if "lora_" in n
    ]
    if not lora_params:
        raise RuntimeError(
            "PeftModel reports no LoRA parameters after load — adapter "
            "install likely matched no target modules."
        )
    nonzero_frac = sum(p.float().abs().sum().item() > 0 for _, p in lora_params) / len(lora_params)
    print(
        f"    LoRA params installed: {len(lora_params)}  "
        f"non-zero fraction: {nonzero_frac:.3f}"
    )
    if nonzero_frac < 0.99:
        print(
            "    WARNING: not all LoRA tensors carry non-zero weights — "
            "the saved adapter may not have populated this model."
        )

    model = model.to(device)
    model.eval()

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    processor = helper.get_processor(base.tokenizer)
    print(f"  Inference model ready on {device}.\n")
    return model, processor


def _to_device(obj: Any, device: str) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1g: ADE/FDE evaluation of teacher on indoor val set"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/teacher/lora_finetune.yaml",
        help="Training YAML — used to recover LoRA hparams and dataset paths.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Saved checkpoint dir, e.g. checkpoints/teacher/checkpoint-500. "
            "Omit to evaluate the zero-shot base Alpamayo (no LoRA) — useful "
            "as a baseline to quantify the LoRA fine-tuning lift."
        ),
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=1,
        help="CUDA device index for inference.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Cap on number of val samples to evaluate.",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=6,
        help="K — number of trajectory samples drawn per scene (multimodal).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.98,
        help="Top-p sampling for the VLM rollout.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for the VLM rollout.",
    )
    parser.add_argument(
        "--max-generation-length",
        type=int,
        default=256,
        help="Max new tokens before <traj_future_start>; 256 is the upstream default.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Per-sample RNG seed for reproducible sampling.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save raw per-sample metrics + aggregated summary.",
    )
    args = parser.parse_args()

    device = f"cuda:{args.gpu}"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    if args.gpu >= torch.cuda.device_count():
        raise RuntimeError(
            f"--gpu {args.gpu} but only {torch.cuda.device_count()} CUDA devices visible"
        )

    from alpalite.data.dataset import IndoorDrivingDataset
    from alpalite.eval.metrics import (
        aggregate_dataset_metrics,
        compute_sample_metrics,
        format_summary,
    )
    from alpalite.teacher.lora_trainer import LoRATeacherConfig

    print("=" * 70)
    print("AlpaLite Phase 1g — Teacher ADE/FDE Evaluation")
    print("=" * 70)
    cfg = LoRATeacherConfig.from_yaml(args.config)
    print(f"  Config:           {args.config}")
    print(f"  Checkpoint:       {args.checkpoint}")
    print(f"  Device:           {device}")
    print(f"  Val dir:          {cfg.val_dir}")
    print(f"  Pseudo multi-view: {cfg.pseudo_multiview}")
    print(f"  Max samples:      {args.max_samples}")
    print(f"  Candidates K:     {args.num_candidates}")
    print(f"  Sampling:         top_p={args.top_p}, temp={args.temperature}")
    print()

    # ── 1. Load inference model + apply LoRA adapter ───────────────────
    model, processor = build_inference_model(
        model_name=cfg.model_name,
        adapter_path=args.checkpoint,
        device=device,
    )

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    model_config = base.config

    # ── 2. Build val dataset in generation mode ────────────────────────
    vla_preprocess_args = {
        "_target_": "alpamayo_r1.processor.qwen_processor.get_preprocess_data_fn_from_model_config",
        "components_order": ["image", "traj_history", "prompt", "traj_future"],
        "components_prompt": ["traj_future"],
        "label_components": ["traj_future"],
        "generation_mode": True,
    }
    val_ds = IndoorDrivingDataset(
        cfg.val_dir,
        model_config=model_config,
        vla_preprocess_args=vla_preprocess_args,
        max_samples=args.max_samples,
        pseudo_multiview=cfg.pseudo_multiview,
    )
    print(f"  Val samples to evaluate: {len(val_ds)}\n")
    dt = float(val_ds.dt)

    # The upstream processor's collate_fn handles padding + label-mask logic.
    from alpamayo_r1.processor.qwen_processor import collate_fn_from_model_config
    from functools import partial
    collate = partial(collate_fn_from_model_config, model_config=model_config)

    # ── 3. Inference loop ──────────────────────────────────────────────
    per_sample: list[dict[str, float]] = []
    t_start = time.time()
    horizons_s = (1.0, 2.0, 3.0)
    print("Running inference...\n")
    for i in range(len(val_ds)):
        sample = val_ds[i]
        # Ground truth — strip leading n_traj_group dim for metrics.
        gt_xyz = sample["ego_future_xyz"][0]  # (T, 3) tensor

        batch = collate([sample])
        batch = _to_device(batch, device)

        torch.cuda.manual_seed_all(args.seed + i)
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred_xyz, _pred_rot = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=batch,
                    top_p=args.top_p,
                    temperature=args.temperature,
                    num_traj_samples=args.num_candidates,
                    num_traj_sets=1,
                    max_generation_length=args.max_generation_length,
                )
        except Exception as e:
            print(f"  [sample {i}] inference FAILED: {e!r}")
            continue

        # pred_xyz: (B=1, num_traj_sets=1, K, T, 3) → (K, T, 3)
        pred_k = pred_xyz[0, 0].detach().cpu().float()
        gt = gt_xyz.detach().cpu().float()
        if torch.isnan(pred_k).any() or torch.isinf(pred_k).any():
            print(f"  [sample {i}] NaN/Inf in prediction — skipping")
            continue

        m = compute_sample_metrics(pred_k, gt, horizons_s=horizons_s, dt=dt)
        per_sample.append(m)

        elapsed = time.time() - t_start
        rate = (i + 1) / max(elapsed, 1e-6)
        eta = (len(val_ds) - i - 1) / max(rate, 1e-6)
        if (i + 1) % 5 == 0 or i == len(val_ds) - 1:
            print(
                f"  [{i + 1:>3}/{len(val_ds)}] "
                f"minADE_full={m['min_ade_full']:.3f}m  "
                f"minFDE_full={m['min_fde_full']:.3f}m  "
                f"({rate:.2f} samples/s, ETA {eta / 60:.1f} min)"
            )

    if not per_sample:
        print("\nNo valid predictions; nothing to aggregate.")
        return 1

    # ── 4. Aggregate + report ──────────────────────────────────────────
    aggregated = aggregate_dataset_metrics(per_sample)
    summary = format_summary(aggregated, horizons_s=horizons_s)
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(summary)
    print()
    total_time = time.time() - t_start
    print(f"Evaluated {len(per_sample)} samples in {total_time / 60:.1f} min "
          f"({total_time / max(len(per_sample), 1):.2f} s/sample).")

    # ── 5. Optional JSON dump ──────────────────────────────────────────
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": args.checkpoint,
            "config": args.config,
            "val_dir": cfg.val_dir,
            "n_samples_attempted": len(val_ds),
            "n_samples_succeeded": len(per_sample),
            "num_candidates": args.num_candidates,
            "top_p": args.top_p,
            "temperature": args.temperature,
            "dt": dt,
            "horizons_s": list(horizons_s),
            "aggregated": aggregated,
            "per_sample": per_sample,
        }
        with out_path.open("w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nFull results saved to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
