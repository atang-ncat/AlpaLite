"""Phase 2 distillation trainer for the AlpaLite student.

Self-contained PyTorch training loop (no HF Trainer / DeepSpeed) — fits
the student's small footprint and avoids HF Trainer's assumption that
the model implements the transformers PreTrainedModel API.

Losses (configurable via `StudentConfig`):

  * **GT BC L1** — for each scene, compute per-candidate L1 against the
    ground-truth future, then min-over-K. Anchors at least one query to
    the demonstrated trajectory regardless of teacher availability.

  * **Teacher KD L1** — Hungarian-matched per-candidate L1 against the
    teacher's K trajectories from the cached targets. Skipped on samples
    that don't have a teacher target (``has_teacher == False``).

  * **Long-horizon down-weight** — multiplicative weight on the per-step
    L1 that drops to ``long_horizon_weight`` for t > 3 s, reflecting the
    Phase 1g observation that the teacher (and base) ≈ identical there.

Optimizer: AdamW (cosine schedule + warmup). Mixed precision: bf16
autocast (no GradScaler needed).

Parallelism: single-GPU by default. If launched under torchrun
(``RANK``/``WORLD_SIZE``/``LOCAL_RANK`` set in env), the trainer wraps
the model in ``DistributedDataParallel`` and uses ``DistributedSampler``
for the train loader. Rank 0 owns printing, evaluation, and checkpoints.

Eval: every `cfg.eval_steps`, runs the student over the val set and
computes ADE/FDE via `alpalite.eval.metrics` so numbers are directly
comparable to the teacher's evaluation outputs in `logs/`.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from alpalite.distillation.dataset import StudentDataset, student_collate
from alpalite.distillation.student_model import (
    AlpaLiteStudent,
    StudentConfig,
    build_student,
)
from alpalite.eval.metrics import (
    aggregate_dataset_metrics,
    compute_sample_metrics,
)


# ─── distributed helpers ────────────────────────────────────────────────


def is_ddp() -> bool:
    """True iff launched under torchrun (i.e. WORLD_SIZE > 1)."""
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return get_rank() == 0


# ─── losses ─────────────────────────────────────────────────────────────


def _long_horizon_weights(
    T: int, dt: float, long_horizon_weight: float, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Per-step multiplicative weight: 1.0 for t<=3s, ``long_horizon_weight`` for t>3s."""
    t_s = torch.arange(T, device=device, dtype=dtype) * dt
    w = torch.where(t_s <= 3.0, torch.ones_like(t_s), torch.full_like(t_s, long_horizon_weight))
    return w  # (T,)


def gt_bc_loss(
    pred_xyz: torch.Tensor,           # (B, K, T, 3)
    gt_xyz: torch.Tensor,             # (B, T, 3)
    step_weight: torch.Tensor,        # (T,)
) -> torch.Tensor:
    """Winner-take-all L1 between student's K queries and GT future."""
    err = (pred_xyz - gt_xyz.unsqueeze(1)).abs()              # (B, K, T, 3)
    per_step = err.mean(dim=-1)                               # (B, K, T)
    weighted = per_step * step_weight                         # (B, K, T)
    per_candidate = weighted.mean(dim=-1)                     # (B, K)
    per_scene = per_candidate.min(dim=-1).values              # (B,)
    return per_scene.mean()


def teacher_kd_loss(
    pred_xyz: torch.Tensor,           # (B, K, T, 3)
    teacher_xyz: torch.Tensor,        # (B, K, T, 3)
    has_teacher: torch.Tensor,        # (B,) bool
    step_weight: torch.Tensor,        # (T,)
) -> torch.Tensor:
    """Hungarian-matched L1 between student and teacher candidates.

    For each scene independently:
        cost[i, j] = mean over t of mean over (xyz) of |student[i] - teacher[j]|
    Then minimize-assignment with the Hungarian algorithm. Loss is the
    mean of the matched costs (with `step_weight` applied).
    """
    B, K, T, _ = pred_xyz.shape
    if not has_teacher.any():
        # No teacher target in this batch; return zero (kept in autograd graph).
        return pred_xyz.sum() * 0.0

    # Compute pairwise weighted-L1 cost matrices on the fp32 path to keep
    # Hungarian numerically stable; permutations are integer so doing the
    # detach + numpy round-trip here is fine.
    diff = (pred_xyz.unsqueeze(2) - teacher_xyz.unsqueeze(1)).abs()  # (B, K, K, T, 3)
    per_step = diff.mean(dim=-1)                                     # (B, K, K, T)
    weighted = per_step * step_weight                                # (B, K, K, T)
    cost = weighted.mean(dim=-1)                                     # (B, K, K)

    losses: list[torch.Tensor] = []
    cost_np = cost.detach().float().cpu().numpy()
    for b in range(B):
        if not bool(has_teacher[b].item()):
            continue
        row, col = linear_sum_assignment(cost_np[b])
        row_t = torch.as_tensor(row, dtype=torch.long, device=cost.device)
        col_t = torch.as_tensor(col, dtype=torch.long, device=cost.device)
        matched = cost[b][row_t, col_t]                              # (K,)
        losses.append(matched.mean())

    return torch.stack(losses).mean()


# ─── trainer ─────────────────────────────────────────────────────────────


class StudentTrainer:
    """bf16 trainer for `AlpaLiteStudent`. DDP-aware when launched via torchrun."""

    def __init__(
        self,
        cfg: StudentConfig,
        model: AlpaLiteStudent,
        train_ds: StudentDataset,
        val_ds: StudentDataset,
        device: str = "cuda:0",
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.ddp = is_ddp()
        self.rank = get_rank()
        self.world_size = get_world_size()
        self.is_main = is_main_process()

        # Move base model to device first, then wrap. `self.model_unwrapped`
        # always refers to the underlying AlpaLiteStudent for state-dict /
        # checkpoint operations; `self.model` is the (possibly-DDP) wrapper
        # used in the forward pass.
        self.model_unwrapped = model.to(device)
        if self.ddp:
            self.model = DDP(
                self.model_unwrapped,
                device_ids=[get_local_rank()],
                output_device=get_local_rank(),
                find_unused_parameters=False,
            )
        else:
            self.model = self.model_unwrapped

        if self.ddp:
            train_sampler = DistributedSampler(
                train_ds,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                drop_last=True,
            )
            self.train_loader = DataLoader(
                train_ds,
                batch_size=cfg.per_device_train_batch_size,
                sampler=train_sampler,
                num_workers=cfg.dataloader_num_workers,
                pin_memory=cfg.dataloader_pin_memory,
                collate_fn=student_collate,
                drop_last=True,
                persistent_workers=cfg.dataloader_num_workers > 0,
            )
            self.train_sampler = train_sampler
        else:
            self.train_loader = DataLoader(
                train_ds,
                batch_size=cfg.per_device_train_batch_size,
                shuffle=True,
                num_workers=cfg.dataloader_num_workers,
                pin_memory=cfg.dataloader_pin_memory,
                collate_fn=student_collate,
                drop_last=True,
                persistent_workers=cfg.dataloader_num_workers > 0,
            )
            self.train_sampler = None

        # Eval runs on rank 0 only (val set is small, ~3.4k samples).
        self.val_loader = DataLoader(
            val_ds,
            batch_size=cfg.per_device_eval_batch_size,
            shuffle=False,
            num_workers=cfg.dataloader_num_workers,
            pin_memory=cfg.dataloader_pin_memory,
            collate_fn=student_collate,
            drop_last=False,
            persistent_workers=cfg.dataloader_num_workers > 0,
        )
        self.val_ds = val_ds
        self.dt = float(val_ds.dt)

        # Only train params with requires_grad=True (DINOv2 is frozen).
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=cfg.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=cfg.weight_decay,
        )

        steps_per_epoch = max(1, len(self.train_loader) // cfg.gradient_accumulation_steps)
        self.total_steps = cfg.num_train_epochs * steps_per_epoch
        self.warmup_steps = max(1, int(cfg.warmup_ratio * self.total_steps))

        self.global_step = 0
        self.output_dir = Path(cfg.output_dir)
        if self.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── learning rate schedule ──────────────────────────────────────────
    def _lr_at(self, step: int) -> float:
        base = self.cfg.learning_rate
        if step < self.warmup_steps:
            return base * (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return 0.5 * base * (1.0 + math.cos(math.pi * progress))

    def _apply_lr(self, step: int) -> float:
        lr = self._lr_at(step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        return lr

    # ── single optimizer step ────────────────────────────────────────────
    def _train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        self.model.train()

        image = batch["image"].to(self.device, non_blocking=True)
        ego_hist_xyz = batch["ego_history_xyz"].to(self.device, non_blocking=True)
        ego_hist_rot = batch["ego_history_rot"].to(self.device, non_blocking=True)
        gt_future = batch["ego_future_xyz"].to(self.device, non_blocking=True)
        teacher_pred = batch["teacher_pred_xyz"].to(self.device, non_blocking=True)
        has_teacher = batch["has_teacher"].to(self.device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg.bf16):
            out = self.model(
                image=image,
                ego_history_xyz=ego_hist_xyz,
                ego_history_rot=ego_hist_rot,
            )
            pred = out["pred_xyz"]                                   # (B, K, T, 3)
            T = pred.shape[2]
            step_w = _long_horizon_weights(
                T, self.dt, self.cfg.long_horizon_weight, pred.device, pred.dtype
            )
            l_gt = gt_bc_loss(pred, gt_future, step_w)
            if self.cfg.teacher_kd_l1_weight > 0:
                l_kd = teacher_kd_loss(pred, teacher_pred, has_teacher, step_w)
            else:
                l_kd = pred.sum() * 0.0
            loss = self.cfg.gt_bc_l1_weight * l_gt + self.cfg.teacher_kd_l1_weight * l_kd

        loss_scaled = loss / self.cfg.gradient_accumulation_steps
        loss_scaled.backward()

        return {
            "loss": float(loss.detach().item()),
            "loss_gt": float(l_gt.detach().item()),
            "loss_kd": float(l_kd.detach().item()),
            "n_with_teacher": int(has_teacher.sum().item()),
        }

    # ── eval ────────────────────────────────────────────────────────────
    @torch.no_grad()
    def evaluate(self) -> dict[str, dict[str, float]] | None:
        """Run val ADE/FDE. Under DDP only rank 0 runs the loop and returns
        results; other ranks return None and wait on the trailing barrier.
        """
        if self.ddp and not self.is_main:
            dist.barrier()
            return None

        self.model_unwrapped.eval()
        per_sample: list[dict[str, float]] = []
        horizons_s = (1.0, 2.0, 3.0)
        for batch in self.val_loader:
            image = batch["image"].to(self.device, non_blocking=True)
            ego_hist_xyz = batch["ego_history_xyz"].to(self.device, non_blocking=True)
            ego_hist_rot = batch["ego_history_rot"].to(self.device, non_blocking=True)
            gt_future = batch["ego_future_xyz"]                      # keep on CPU for metric

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg.bf16):
                out = self.model_unwrapped(
                    image=image,
                    ego_history_xyz=ego_hist_xyz,
                    ego_history_rot=ego_hist_rot,
                )
            pred = out["pred_xyz"].detach().float().cpu()             # (B, K, T, 3)

            for b in range(pred.shape[0]):
                m = compute_sample_metrics(
                    pred[b], gt_future[b], horizons_s=horizons_s, dt=self.dt
                )
                per_sample.append(m)

        agg = aggregate_dataset_metrics(per_sample)
        if self.ddp:
            dist.barrier()
        return agg

    # ── checkpointing ───────────────────────────────────────────────────
    def save_checkpoint(self, name: str) -> Path | None:
        """Rank 0 only. Other ranks return None but participate in the barrier."""
        if self.ddp and not self.is_main:
            dist.barrier()
            return None
        ckpt_dir = self.output_dir / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model_unwrapped.state_dict(), ckpt_dir / "model.pt")
        torch.save(self.optimizer.state_dict(), ckpt_dir / "optimizer.pt")
        with (ckpt_dir / "trainer_state.json").open("w") as f:
            json.dump({"global_step": self.global_step}, f)
        with (ckpt_dir / "config.json").open("w") as f:
            json.dump(asdict(self.cfg), f, indent=2)
        if self.ddp:
            dist.barrier()
        return ckpt_dir

    def load_checkpoint(self, ckpt_dir: str | Path) -> None:
        from alpalite.distillation.student_model import load_student_checkpoint

        ckpt_dir = Path(ckpt_dir)
        state = torch.load(ckpt_dir / "model.pt", map_location=self.device)
        load_student_checkpoint(self.model_unwrapped, state, strict=True)
        if (ckpt_dir / "optimizer.pt").exists():
            self.optimizer.load_state_dict(
                torch.load(ckpt_dir / "optimizer.pt", map_location=self.device)
            )
        if (ckpt_dir / "trainer_state.json").exists():
            with (ckpt_dir / "trainer_state.json").open() as f:
                state = json.load(f)
            self.global_step = int(state.get("global_step", 0))

    # ── main loop ───────────────────────────────────────────────────────
    def _log(self, msg: str) -> None:
        if self.is_main:
            print(msg)

    def train(self, max_steps: int | None = None) -> None:
        cfg = self.cfg
        accum = cfg.gradient_accumulation_steps
        n_train_batches = len(self.train_loader)
        effective_bs = (
            cfg.per_device_train_batch_size * accum * self.world_size
        )
        self._log(
            f"Starting training: total_steps={self.total_steps}, "
            f"warmup={self.warmup_steps}, batches/epoch={n_train_batches}, "
            f"accum={accum}, world_size={self.world_size}, "
            f"per_device_bs={cfg.per_device_train_batch_size}, "
            f"effective_bs={effective_bs}"
        )

        recent: list[float] = []
        t0 = time.time()
        for epoch in range(cfg.num_train_epochs):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
            for batch_i, batch in enumerate(self.train_loader):
                lr = self._apply_lr(self.global_step)
                metrics = self._train_step(batch)
                recent.append(metrics["loss"])

                if (batch_i + 1) % accum == 0:
                    if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            cfg.max_grad_norm,
                        )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1

                    if self.is_main and self.global_step % cfg.logging_steps == 0:
                        avg = sum(recent[-cfg.logging_steps * accum:]) / max(
                            1, min(len(recent), cfg.logging_steps * accum)
                        )
                        elapsed = time.time() - t0
                        rate = self.global_step / max(elapsed, 1e-6)
                        print(
                            f"  step {self.global_step:>6}/{self.total_steps}  "
                            f"epoch {epoch + 1}/{cfg.num_train_epochs}  "
                            f"loss={avg:.4f} "
                            f"(gt={metrics['loss_gt']:.4f}, kd={metrics['loss_kd']:.4f}) "
                            f"lr={lr:.2e}  {rate:.2f} steps/s"
                        )

                    if cfg.eval_strategy == "steps" and self.global_step % cfg.eval_steps == 0:
                        agg = self.evaluate()
                        if self.is_main and agg is not None:
                            m_full = agg["min_ade_full"]["mean"]
                            f_full = agg["min_fde_full"]["mean"]
                            m_1s = agg["min_ade_h1.0s"]["mean"]
                            m_3s = agg["min_ade_h3.0s"]["mean"]
                            print(
                                f"    eval @ step {self.global_step}: "
                                f"minADE 1s={m_1s:.3f}  3s={m_3s:.3f}  full={m_full:.3f}  "
                                f"minFDE full={f_full:.3f}"
                            )
                            eval_log = self.output_dir / "eval_history.jsonl"
                            with eval_log.open("a") as f:
                                f.write(
                                    json.dumps(
                                        {"step": self.global_step, "aggregated": agg}
                                    )
                                    + "\n"
                                )

                    if cfg.save_strategy == "steps" and self.global_step % cfg.save_steps == 0:
                        path = self.save_checkpoint(f"checkpoint-{self.global_step}")
                        if self.is_main:
                            print(f"    saved checkpoint -> {path}")

                    if max_steps is not None and self.global_step >= max_steps:
                        self._log(f"  reached max_steps={max_steps}, stopping.")
                        self.save_checkpoint(f"checkpoint-{self.global_step}")
                        return

        final_path = self.save_checkpoint(f"checkpoint-{self.global_step}")
        self._log(f"\nTraining done. Final checkpoint at {final_path}")


# ─── builders ────────────────────────────────────────────────────────────


def build_datasets(cfg: StudentConfig) -> tuple[StudentDataset, StudentDataset]:
    train_npz = Path(cfg.teacher_targets_dir) / "train.npz"
    val_npz = Path(cfg.teacher_targets_dir) / "val.npz"
    train_ds = StudentDataset(
        cfg.train_dir,
        image_size=cfg.image_size if hasattr(cfg, "image_size") else 224,
        history_num_steps=cfg.history_num_steps,
        teacher_targets_npz=str(train_npz) if train_npz.exists() else None,
    )
    val_ds = StudentDataset(
        cfg.val_dir,
        image_size=cfg.image_size if hasattr(cfg, "image_size") else 224,
        history_num_steps=cfg.history_num_steps,
        teacher_targets_npz=str(val_npz) if val_npz.exists() else None,
    )
    return train_ds, val_ds


def build_trainer(cfg: StudentConfig, device: str = "cuda:0") -> StudentTrainer:
    model = build_student(cfg)
    train_ds, val_ds = build_datasets(cfg)
    return StudentTrainer(cfg, model, train_ds, val_ds, device=device)
