"""LoRA fine-tuning of Alpamayo-R1 teacher on indoor driving data.

Wraps upstream NVIDIA Alpamayo-R1 training components:

  * `finetune.sft.models.sft_base_model.TrainableReasoningVLA` — the model
    (extends `alpamayo_r1.models.base_model.ReasoningVLA` with a trajectory+CoC
    next-token cross-entropy loss in `forward`).
  * `finetune.sft.trainer.ReasoningVLA_Trainer` / `TrainingArguments` — HF
    `Trainer` subclass supporting per-module-prefix `lr_multiplier`.
  * `alpamayo_r1.processor.qwen_processor.collate_fn_from_model_config` — the
    image-aware collate + `labels_mask` builder.

Only the VLM is touched via LoRA adapters; all base weights stay frozen.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from alpalite.data.dataset import IndoorDrivingDataset

# Upstream ships `alpamayo_r1` as an installable wheel but its sibling `finetune/`
# tree (which houses `finetune.sft.trainer.ReasoningVLA_Trainer` + the trainable
# model) is not packaged (pyproject only exports `src/alpamayo_r1` and
# `finetune/rl`). Put the repo root on sys.path so `from finetune.sft...` works.
_UPSTREAM_ROOT = Path(__file__).resolve().parents[3] / "alpamayo-upstream"
if _UPSTREAM_ROOT.is_dir() and str(_UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM_ROOT))


@dataclass
class LoRATeacherConfig:
    """In-memory representation of configs/teacher/lora_finetune.yaml."""

    model_name: str = "nvidia/Alpamayo-R1-10B"
    vlm_name: str = "Qwen/Qwen3-VL-8B-Instruct"
    output_dir: str = "checkpoints/teacher"

    train_dir: str = "alpalite-dataset/indoor_driving/train"
    val_dir: str = "alpalite-dataset/indoor_driving/val"
    max_train_samples: int | None = None
    max_val_samples: int | None = None

    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )

    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"
    bf16: bool = True
    gradient_checkpointing: bool = True

    logging_steps: int = 10
    save_strategy: str = "steps"
    save_steps: int = 500
    eval_strategy: str = "steps"
    eval_steps: int = 500
    save_total_limit: int | None = None  # None = keep every checkpoint (HF default)
    seed: int = 42

    dataloader_num_workers: int = 2
    dataloader_pin_memory: bool = True
    report_to: str = "none"
    wandb_project: str = "alpalite-teacher"
    wandb_run_name: str | None = None

    deepspeed_config: str | None = None
    max_steps: int = -1

    pseudo_multiview: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LoRATeacherConfig":
        cfg = OmegaConf.load(str(path))
        cfg = OmegaConf.to_container(cfg, resolve=True)

        def get(*keys, default=None):
            cur = cfg
            for k in keys:
                if not isinstance(cur, dict) or k not in cur:
                    return default
                cur = cur[k]
            return cur

        inst = cls()
        inst.model_name = get("model", "name", default=inst.model_name)
        inst.output_dir = get("training", "output_dir", default=inst.output_dir)

        inst.train_dir = get("dataset", "train_dir", default=inst.train_dir)
        inst.val_dir = get("dataset", "val_dir", default=inst.val_dir)
        inst.max_train_samples = get("dataset", "max_train_samples", default=inst.max_train_samples)
        inst.max_val_samples = get("dataset", "max_val_samples", default=inst.max_val_samples)
        inst.dataloader_num_workers = get(
            "dataset", "num_workers", default=inst.dataloader_num_workers
        )
        inst.dataloader_pin_memory = get(
            "dataset", "pin_memory", default=inst.dataloader_pin_memory
        )
        inst.pseudo_multiview = get(
            "dataset", "pseudo_multiview", default=inst.pseudo_multiview
        )

        inst.lora_rank = get("lora", "rank", default=inst.lora_rank)
        inst.lora_alpha = get("lora", "alpha", default=inst.lora_alpha)
        inst.lora_dropout = get("lora", "dropout", default=inst.lora_dropout)
        tgt = get("lora", "target_modules", default=None)
        if tgt is not None:
            inst.lora_target_modules = list(tgt)

        t = cfg.get("training", {})
        inst.num_train_epochs = t.get("num_epochs", inst.num_train_epochs)
        inst.per_device_train_batch_size = t.get("batch_size", inst.per_device_train_batch_size)
        inst.gradient_accumulation_steps = t.get(
            "gradient_accumulation_steps", inst.gradient_accumulation_steps
        )
        inst.learning_rate = t.get("learning_rate", inst.learning_rate)
        inst.lr_scheduler_type = t.get("lr_scheduler", inst.lr_scheduler_type)
        inst.warmup_ratio = t.get("warmup_ratio", inst.warmup_ratio)
        inst.weight_decay = t.get("weight_decay", inst.weight_decay)
        inst.max_grad_norm = t.get("max_grad_norm", inst.max_grad_norm)
        inst.bf16 = t.get("bf16", inst.bf16)
        inst.seed = t.get("seed", inst.seed)
        inst.save_strategy = t.get("save_strategy", inst.save_strategy)
        inst.save_steps = t.get("save_steps", inst.save_steps)
        inst.eval_strategy = t.get("evaluation_strategy", inst.eval_strategy)
        inst.eval_steps = t.get("eval_steps", inst.eval_steps)
        inst.logging_steps = t.get("logging_steps", inst.logging_steps)
        inst.save_total_limit = t.get("save_total_limit", inst.save_total_limit)
        inst.gradient_checkpointing = t.get(
            "gradient_checkpointing", inst.gradient_checkpointing
        )
        inst.vlm_name = get("model", "vlm_name", default=inst.vlm_name)

        ds = cfg.get("deepspeed", {})
        if ds.get("enabled", False):
            inst.deepspeed_config = ds.get("config", None)

        wb = cfg.get("wandb", {})
        if wb.get("enabled", False):
            inst.report_to = "wandb"
            inst.wandb_project = wb.get("project", inst.wandb_project)
            inst.wandb_run_name = wb.get("name", None)

        return inst


def _resolve_checkpoint_dir(model_name_or_path: str) -> str:
    """Return a local snapshot dir for `model_name_or_path`, downloading if needed."""
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(model_name_or_path)


_EGO_TRAJ_KEYS: tuple[str, ...] = (
    "ego_history_xyz",
    "ego_history_rot",
    "ego_future_xyz",
    "ego_future_rot",
)


def _cast_ego_traj_kwargs_to_fp32(
    module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Forward pre-hook: cast ego-trajectory kwargs to fp32.

    Under DeepSpeed bf16 (and HF `accelerate` in bf16 mode), all tensor inputs
    arriving at `model.forward` get cast to bf16. The upstream trajectory
    tokenizer (`UnicycleAccelCurvatureActionSpace.traj_to_action`) calls
    `torch.linalg.cholesky`, which has no cuSOLVER bf16 kernel and raises
    `NotImplementedError: "cholesky_cusolver" not implemented for 'BFloat16'`.

    Casting just these four tensors back to fp32 is safe: they are consumed
    only by the (no-grad, autocast-disabled) tokenizer which produces integer
    action tokens — no bf16 compute is sacrificed.
    """
    for key in _EGO_TRAJ_KEYS:
        t = kwargs.get(key)
        if torch.is_tensor(t) and t.dtype != torch.float32:
            kwargs[key] = t.to(torch.float32)
    return args, kwargs


def build_model(cfg: LoRATeacherConfig) -> torch.nn.Module:
    """Load Alpamayo-R1 as `TrainableReasoningVLA` and apply LoRA to the VLM."""
    import alpamayo_r1.models.alpamayo_r1  # noqa: F401
    from finetune.sft.models.sft_base_model import TrainableReasoningVLA
    from peft import LoraConfig, get_peft_model

    ckpt_dir = _resolve_checkpoint_dir(cfg.model_name)
    model = TrainableReasoningVLA.from_alpamayo_checkpoint(
        checkpoint_path=ckpt_dir, vlm_name_or_path=cfg.vlm_name
    )

    # See `_cast_ego_traj_kwargs_to_fp32` above — required for DeepSpeed bf16.
    model.register_forward_pre_hook(_cast_ego_traj_kwargs_to_fp32, with_kwargs=True)

    for p in model.parameters():
        p.requires_grad = False

    # task_type is left unset. peft's "CAUSAL_LM" task type installs hooks that
    # expect `prepare_inputs_for_generation` on the base model; Alpamayo's
    # TrainableReasoningVLA uses a custom trajectory-sampling inference path
    # (not HF generation), so plain adapters are what we want.
    lora_cfg = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    return model


def _build_vla_preprocess_args(generation_mode: bool = False) -> dict[str, Any]:
    return {
        "_target_": "alpamayo_r1.processor.qwen_processor.get_preprocess_data_fn_from_model_config",
        "components_order": ["image", "traj_history", "prompt", "traj_future"],
        "components_prompt": ["traj_future"],
        "label_components": ["traj_future"],
        "generation_mode": generation_mode,
    }


def build_datasets(
    cfg: LoRATeacherConfig, model_config: Any
) -> tuple[IndoorDrivingDataset, IndoorDrivingDataset]:
    train_ds = IndoorDrivingDataset(
        cfg.train_dir,
        model_config=model_config,
        vla_preprocess_args=_build_vla_preprocess_args(generation_mode=False),
        max_samples=cfg.max_train_samples,
        pseudo_multiview=cfg.pseudo_multiview,
    )
    val_ds = IndoorDrivingDataset(
        cfg.val_dir,
        model_config=model_config,
        vla_preprocess_args=_build_vla_preprocess_args(generation_mode=False),
        max_samples=cfg.max_val_samples,
        pseudo_multiview=cfg.pseudo_multiview,
    )
    return train_ds, val_ds


def build_trainer(cfg: LoRATeacherConfig) -> Any:
    """Wire together model, datasets, collate_fn, and HF Trainer.

    Returns a trainer ready to call `.train()`.
    """
    from finetune.sft.trainer import ReasoningVLA_Trainer, TrainingArguments
    from alpamayo_r1.processor.qwen_processor import collate_fn_from_model_config
    from functools import partial

    os.makedirs(cfg.output_dir, exist_ok=True)

    model = build_model(cfg)
    # peft wraps the TrainableReasoningVLA; the inner config is unchanged
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    model_config = base.config

    train_ds, val_ds = build_datasets(cfg, model_config)
    data_collator = partial(collate_fn_from_model_config, model_config=model_config)

    ta_kwargs: dict[str, Any] = dict(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        bf16=cfg.bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=cfg.logging_steps,
        save_strategy=cfg.save_strategy,
        eval_strategy=cfg.eval_strategy,
        save_total_limit=cfg.save_total_limit,
        seed=cfg.seed,
        dataloader_num_workers=cfg.dataloader_num_workers,
        dataloader_pin_memory=cfg.dataloader_pin_memory,
        remove_unused_columns=False,
        report_to=cfg.report_to,
        run_name=cfg.wandb_run_name,
        deepspeed=cfg.deepspeed_config,
        max_steps=cfg.max_steps,
        ddp_find_unused_parameters=False,
    )
    if cfg.save_strategy == "steps":
        ta_kwargs["save_steps"] = cfg.save_steps
    if cfg.eval_strategy == "steps":
        ta_kwargs["eval_steps"] = cfg.eval_steps
    training_args = TrainingArguments(**ta_kwargs)
    if cfg.report_to == "wandb":
        os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)

    trainer = ReasoningVLA_Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )
    return trainer


def count_trainable_parameters(model: torch.nn.Module) -> dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total}
