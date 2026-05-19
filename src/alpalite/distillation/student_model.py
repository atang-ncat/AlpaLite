"""AlpaLite Phase 2 — student model.

A compact trajectory regressor for single-camera indoor driving, designed
to distill from the Alpamayo-R1 + LoRA teacher
(`scripts/evaluate_teacher.py` baseline) and run real-time on Jetson AGX
Orin.

Architecture (Option A, see configs/distillation/distill.yaml):

    image (B, 3, H, W) ---> DINOv2 ViT-B/14 (frozen, 86 M params)
                              -> patch tokens (B, N_img=256, 768)
                              -> linear proj -> (B, 256, d_model)
    ego_history (B, T_hist, 9 = xyz + rot6d) -> per-step MLP
                                              -> (B, T_hist, d_model)

    [concat] -> context tokens (B, N_img + T_hist, d_model)

    K learnable trajectory queries (K, d_model)
        -> fusion transformer (TransformerDecoder, num_layers, d_model,
            cross-attends queries -> context)
        -> (B, K, d_model)
    -> trajectory head (MLP) -> (B, K, T_future, 3)

Output `pred_xyz` matches the shape used by the teacher's
`sample_trajectories_from_data_with_vlm_rollout` after stripping its
leading n_traj_group axis, so the same `alpalite.eval.metrics` works
unchanged.

Total trainable params ~60 M (DINOv2 frozen). Inference target on Orin:
~50-100 ms in INT8 -> 10-20 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf


@dataclass
class StudentConfig:
    """Hyper-parameters for the student model + distillation training."""

    # ── architecture ──────────────────────────────────────────────
    vision_backbone: str = "facebook/dinov2-base"
    image_size: int = 224
    vision_freeze: bool = True

    history_num_steps: int = 12
    history_rot_repr: str = "rot6d"          # 9-dim per step (3 xyz + 6 rot6d)
    history_hidden_dim: int = 512

    d_model: int = 512
    fusion_num_layers: int = 4
    fusion_n_heads: int = 8
    fusion_mlp_ratio: int = 4
    fusion_dropout: float = 0.1
    num_queries: int = 6

    traj_num_future_steps: int = 64
    traj_output_dim: int = 3
    traj_head_hidden_dim: int = 512
    traj_head_num_layers: int = 2

    # ── losses (consumed by the trainer, kept here for one-stop config) ─
    gt_bc_l1_weight: float = 1.0
    teacher_kd_l1_weight: float = 1.0
    long_horizon_weight: float = 0.5         # multiplier on t > 3 s
    diversity_weight: float = 0.0

    # ── training ──────────────────────────────────────────────────
    output_dir: str = "checkpoints/student_v1"
    num_train_epochs: int = 30
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0
    bf16: bool = True
    seed: int = 42

    save_strategy: str = "steps"
    save_steps: int = 1000
    eval_strategy: str = "steps"
    eval_steps: int = 1000
    logging_steps: int = 20
    save_total_limit: int | None = None

    # ── dataset ───────────────────────────────────────────────────
    train_dir: str = "alpalite-dataset/indoor_driving/train"
    val_dir: str = "alpalite-dataset/indoor_driving/val"
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True

    teacher_targets_stride: int = 4
    teacher_targets_dir: str = "checkpoints/teacher_r64_e5_targets"

    image_crop: str = "center_square"
    pseudo_multiview: bool = False

    # ── teacher (used only by the target-generation script) ───────
    teacher_config: str = "configs/teacher/lora_finetune_r64_e5.yaml"
    teacher_checkpoint: str = "checkpoints/teacher_r64_e5/checkpoint-2400"
    teacher_num_candidates: int = 6
    teacher_top_p: float = 0.98
    teacher_temperature: float = 0.6

    # ── logging ───────────────────────────────────────────────────
    report_to: str = "none"
    wandb_project: str = "alpalite-student"
    wandb_run_name: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "StudentConfig":
        cfg = OmegaConf.to_container(OmegaConf.load(str(path)), resolve=True)
        inst = cls()

        def g(*keys, default=None):
            cur: Any = cfg
            for k in keys:
                if not isinstance(cur, dict) or k not in cur:
                    return default
                cur = cur[k]
            return cur

        # model
        inst.vision_backbone = g("model", "vision", "backbone", default=inst.vision_backbone)
        inst.image_size = g("model", "vision", "image_size", default=inst.image_size)
        inst.vision_freeze = g("model", "vision", "freeze", default=inst.vision_freeze)

        inst.history_num_steps = g("model", "history", "num_steps", default=inst.history_num_steps)
        inst.history_rot_repr = g("model", "history", "rot_repr", default=inst.history_rot_repr)
        inst.history_hidden_dim = g(
            "model", "history", "hidden_dim", default=inst.history_hidden_dim
        )

        inst.d_model = g("model", "fusion", "d_model", default=inst.d_model)
        inst.fusion_num_layers = g(
            "model", "fusion", "num_layers", default=inst.fusion_num_layers
        )
        inst.fusion_n_heads = g("model", "fusion", "n_heads", default=inst.fusion_n_heads)
        inst.fusion_mlp_ratio = g(
            "model", "fusion", "mlp_ratio", default=inst.fusion_mlp_ratio
        )
        inst.fusion_dropout = g("model", "fusion", "dropout", default=inst.fusion_dropout)
        inst.num_queries = g("model", "fusion", "num_queries", default=inst.num_queries)

        inst.traj_num_future_steps = g(
            "model", "trajectory_head", "num_future_steps", default=inst.traj_num_future_steps
        )
        inst.traj_output_dim = g(
            "model", "trajectory_head", "output_dim", default=inst.traj_output_dim
        )
        inst.traj_head_hidden_dim = g(
            "model", "trajectory_head", "hidden_dim", default=inst.traj_head_hidden_dim
        )
        inst.traj_head_num_layers = g(
            "model", "trajectory_head", "num_layers", default=inst.traj_head_num_layers
        )

        # losses
        inst.gt_bc_l1_weight = g("losses", "gt_bc_l1_weight", default=inst.gt_bc_l1_weight)
        inst.teacher_kd_l1_weight = g(
            "losses", "teacher_kd_l1_weight", default=inst.teacher_kd_l1_weight
        )
        inst.long_horizon_weight = g(
            "losses", "long_horizon_weight", default=inst.long_horizon_weight
        )
        inst.diversity_weight = g("losses", "diversity_weight", default=inst.diversity_weight)

        # training
        t = cfg.get("training", {}) if isinstance(cfg, dict) else {}
        inst.output_dir = t.get("output_dir", inst.output_dir)
        inst.num_train_epochs = t.get("num_epochs", inst.num_train_epochs)
        inst.per_device_train_batch_size = t.get(
            "per_device_train_batch_size", inst.per_device_train_batch_size
        )
        inst.per_device_eval_batch_size = t.get(
            "per_device_eval_batch_size", inst.per_device_eval_batch_size
        )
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

        # dataset
        d = cfg.get("dataset", {}) if isinstance(cfg, dict) else {}
        inst.train_dir = d.get("train_dir", inst.train_dir)
        inst.val_dir = d.get("val_dir", inst.val_dir)
        inst.dataloader_num_workers = d.get("num_workers", inst.dataloader_num_workers)
        inst.dataloader_pin_memory = d.get("pin_memory", inst.dataloader_pin_memory)
        inst.teacher_targets_stride = d.get(
            "teacher_targets_stride", inst.teacher_targets_stride
        )
        inst.teacher_targets_dir = d.get("teacher_targets_dir", inst.teacher_targets_dir)
        inst.image_crop = d.get("image_crop", inst.image_crop)
        inst.pseudo_multiview = d.get("pseudo_multiview", inst.pseudo_multiview)

        # teacher
        tch = cfg.get("teacher", {}) if isinstance(cfg, dict) else {}
        inst.teacher_config = tch.get("config", inst.teacher_config)
        inst.teacher_checkpoint = tch.get("checkpoint", inst.teacher_checkpoint)
        inst.teacher_num_candidates = tch.get("num_candidates", inst.teacher_num_candidates)
        inst.teacher_top_p = tch.get("top_p", inst.teacher_top_p)
        inst.teacher_temperature = tch.get("temperature", inst.teacher_temperature)

        # wandb
        wb = cfg.get("wandb", {}) if isinstance(cfg, dict) else {}
        if wb.get("enabled", False):
            inst.report_to = "wandb"
            inst.wandb_project = wb.get("project", inst.wandb_project)
            inst.wandb_run_name = wb.get("name", None)

        return inst


# ─── helper modules ────────────────────────────────────────────────────


def _rotmat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 6).

    The 6D continuous rotation representation of Zhou et al. 2019, equal
    to the first two columns of R. Bypasses the discontinuities of
    quaternions / Euler angles for regression. Inverse via Gram-Schmidt.
    """
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >=1, got {num_layers}")
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.GELU()]
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _HistoryEncoder(nn.Module):
    """Per-step MLP over (xyz, rot6d) -> per-step token at d_model."""

    def __init__(self, in_dim: int, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj = _MLP(in_dim, hidden_dim, d_model, num_layers=2)

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        # hist: (B, T_hist, in_dim) -> (B, T_hist, d_model)
        return self.proj(hist)


class _VisionEncoder(nn.Module):
    """DINOv2 patch-token encoder + linear projection to d_model.

    Always returns patch tokens excluding the CLS token. Optionally frozen
    (`requires_grad_(False)` and `.eval()` mode kept consistent across
    train/eval — frozen Vision Transformer dropout would otherwise be
    active in training mode).
    """

    def __init__(self, backbone: str, d_model: int, freeze: bool = True) -> None:
        super().__init__()
        from transformers import AutoModel

        self.backbone_name = backbone
        self.encoder = AutoModel.from_pretrained(backbone)
        hidden = self.encoder.config.hidden_size
        self.proj = nn.Linear(hidden, d_model)
        self.frozen = freeze
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True) -> "_VisionEncoder":
        super().train(mode)
        if self.frozen:
            # Keep BN/dropout in the frozen encoder in eval semantics.
            self.encoder.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, 3, H, W). DINOv2 returns last_hidden_state of shape
        # (B, 1 + N_patches, hidden). Drop CLS at index 0.
        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            out = self.encoder(pixel_values=images).last_hidden_state  # (B, 1+N, hidden)
        feats = out[:, 1:, :]  # (B, N, hidden)
        return self.proj(feats)  # (B, N, d_model)


# ─── student model ─────────────────────────────────────────────────────


class AlpaLiteStudent(nn.Module):
    """DINOv2 + history-MLP + DETR-style fusion + trajectory regressor.

    Forward signature mirrors the per-sample dict produced by
    ``IndoorDrivingDataset`` (with leading n_traj_group=1 axis stripped),
    so a thin collate adapter can feed both teacher and student from the
    same dataset.

    Args (forward):
        image:       (B, 3, H, W), float, in DINOv2 input space
                     (already normalized + resized).
        ego_history_xyz: (B, T_hist, 3) float, ego frame.
        ego_history_rot: (B, T_hist, 3, 3) float, ego frame (will be
                     converted to rot6d internally).

    Returns:
        dict with key ``pred_xyz`` of shape (B, K, T_future, 3).
        Output is in the same convention as
        ``teacher.sample_trajectories_from_data_with_vlm_rollout``'s
        pred_xyz[:, 0] (the first n_traj_group), so downstream metric
        code is identical.
    """

    def __init__(self, cfg: StudentConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.vision = _VisionEncoder(
            cfg.vision_backbone, d_model=cfg.d_model, freeze=cfg.vision_freeze
        )

        # 3 xyz + 6 rot6d per step (other rot reprs are not implemented yet)
        if cfg.history_rot_repr != "rot6d":
            raise NotImplementedError(
                f"history_rot_repr={cfg.history_rot_repr!r} not supported; only 'rot6d'"
            )
        hist_in_dim = 3 + 6
        self.history = _HistoryEncoder(
            in_dim=hist_in_dim, d_model=cfg.d_model, hidden_dim=cfg.history_hidden_dim
        )

        # Learnable positional embeddings for the fusion transformer:
        # one set for the image patch tokens (eagerly sized from
        # cfg.image_size & DINOv2 patch=14) and one for the history tokens.
        # DINOv2 already supplies its own internal pos enc, so this is
        # only to disambiguate positions across the concatenated stream.
        self.history_pos = nn.Parameter(torch.zeros(1, cfg.history_num_steps, cfg.d_model))
        nn.init.trunc_normal_(self.history_pos, std=0.02)
        n_img_tokens = (cfg.image_size // 14) ** 2  # DINOv2 patch=14, CLS dropped
        self._image_pos = nn.Parameter(torch.zeros(1, n_img_tokens, cfg.d_model))
        nn.init.trunc_normal_(self._image_pos, std=0.02)

        # DETR-style learnable trajectory queries.
        self.queries = nn.Parameter(torch.zeros(cfg.num_queries, cfg.d_model))
        nn.init.trunc_normal_(self.queries, std=0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.fusion_n_heads,
            dim_feedforward=cfg.d_model * cfg.fusion_mlp_ratio,
            dropout=cfg.fusion_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerDecoder(decoder_layer, num_layers=cfg.fusion_num_layers)

        self.traj_head = _MLP(
            in_dim=cfg.d_model,
            hidden_dim=cfg.traj_head_hidden_dim,
            out_dim=cfg.traj_num_future_steps * cfg.traj_output_dim,
            num_layers=cfg.traj_head_num_layers,
        )

    def _ensure_image_pos(self, n_tokens: int, device: torch.device, dtype: torch.dtype) -> None:
        """Re-size _image_pos if the actual image produces a different number
        of tokens than ``cfg.image_size`` would imply. No-op in the common
        case (fixed-resolution inference).
        """
        if self._image_pos.shape[1] != n_tokens:
            pe = torch.zeros(1, n_tokens, self.cfg.d_model, device=device, dtype=dtype)
            nn.init.trunc_normal_(pe, std=0.02)
            self._image_pos = nn.Parameter(pe)

    def forward(
        self,
        image: torch.Tensor,
        ego_history_xyz: torch.Tensor,
        ego_history_rot: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B = image.shape[0]
        T_hist = ego_history_xyz.shape[1]
        if T_hist != self.cfg.history_num_steps:
            raise ValueError(
                f"ego_history length {T_hist} != configured {self.cfg.history_num_steps}"
            )

        # ── vision tokens ────────────────────────────────────────
        img_tokens = self.vision(image)  # (B, N_img, d_model)
        self._ensure_image_pos(img_tokens.shape[1], img_tokens.device, img_tokens.dtype)
        img_tokens = img_tokens + self._image_pos

        # ── history tokens ───────────────────────────────────────
        rot6d = _rotmat_to_rot6d(ego_history_rot)  # (B, T_hist, 6)
        hist_in = torch.cat([ego_history_xyz, rot6d], dim=-1)  # (B, T_hist, 9)
        hist_tokens = self.history(hist_in)  # (B, T_hist, d_model)
        hist_tokens = hist_tokens + self.history_pos.to(hist_tokens.dtype)

        memory = torch.cat([img_tokens, hist_tokens], dim=1)  # (B, N_img + T_hist, d)

        # ── trajectory queries cross-attend memory ───────────────
        q = self.queries.unsqueeze(0).expand(B, -1, -1).to(memory.dtype)  # (B, K, d)
        q_out = self.fusion(tgt=q, memory=memory)  # (B, K, d)

        # ── trajectory regression ────────────────────────────────
        traj_flat = self.traj_head(q_out)  # (B, K, T_future * 3)
        pred_xyz = traj_flat.view(
            B, self.cfg.num_queries, self.cfg.traj_num_future_steps, self.cfg.traj_output_dim
        )
        return {"pred_xyz": pred_xyz}

    @torch.no_grad()
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def num_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# Convenience builder used by training/eval scripts.
def build_student(cfg: StudentConfig) -> AlpaLiteStudent:
    model = AlpaLiteStudent(cfg)
    return model


def load_student_checkpoint(
    model: AlpaLiteStudent,
    state_dict: dict[str, torch.Tensor],
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load a student state dict, transparently fixing legacy keys.

    Older checkpoints (pre fix) saved the image positional embedding under
    BOTH ``_image_pos`` and ``_image_pos_param`` due to a redundant
    ``register_parameter`` call. Both pointed at the same tensor, so we
    drop the duplicate before loading.

    Returns the underlying ``(missing_keys, unexpected_keys)`` from
    ``Module.load_state_dict``.
    """
    state_dict = dict(state_dict)
    legacy = state_dict.pop("_image_pos_param", None)
    if legacy is not None and "_image_pos" not in state_dict:
        state_dict["_image_pos"] = legacy
    result = model.load_state_dict(state_dict, strict=strict)
    return list(result.missing_keys), list(result.unexpected_keys)
