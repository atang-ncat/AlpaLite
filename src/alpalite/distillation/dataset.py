"""Student-side dataset for Phase 2 distillation.

Wraps the same indoor driving export read by `IndoorDrivingDataset` but
returns a slimmed-down sample shaped for the student:

    image:           (3, H, W) float32 — single forward frame, ImageNet-
                     normalized at the configured resolution
    ego_history_xyz: (T_hist, 3)
    ego_history_rot: (T_hist, 3, 3)
    ego_future_xyz:  (T_future, 3)        ground-truth, used by GT BC loss
    ego_future_rot:  (T_future, 3, 3)
    sample_index:    int                  index into the underlying
                                          IndoorDrivingDataset (also used
                                          to look up teacher targets)
    teacher_pred_xyz: (K, T_future, 3) or None
    has_teacher:     bool

The split's teacher targets are loaded from
``<targets_dir>/{train|val}.npz`` if present. The file layout is:

    indices  : int64  (M,)                 sample indices that have targets
    pred_xyz : float32 (M, K, T_future, 3) teacher trajectories per sample

Missing samples (e.g. when teacher generation was sharded and you only
have a partial cache) yield ``has_teacher=False`` and ``teacher_pred_xyz=None``;
the trainer treats those samples as GT-BC-only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from alpalite.data.dataset import IndoorDrivingDataset


# ImageNet RGB mean/std — what DINOv2 (and most ViTs) expect.
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def _center_square_resize(bgr: np.ndarray, out_size: int) -> np.ndarray:
    """Center-crop to a square then resize to (out_size, out_size).

    Source frames are 1280x720; this keeps full vertical FoV and discards
    the wide outer side bands. Safe for indoor driving where path-relevant
    pixels concentrate in the center.
    """
    h, w = bgr.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    bgr = bgr[y0 : y0 + s, x0 : x0 + s]
    return cv2.resize(bgr, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def _preprocess_frame(bgr: np.ndarray, image_size: int) -> torch.Tensor:
    """BGR uint8 (H, W, 3) -> normalized float32 (3, image_size, image_size)."""
    bgr = _center_square_resize(bgr, image_size)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0
    return (t - _IMAGENET_MEAN) / _IMAGENET_STD


class StudentDataset(Dataset):
    """Slim trajectory-only dataset for the student model.

    Internally instantiates an `IndoorDrivingDataset` (without the
    Alpamayo VLA preprocess hook, so no `transformers` model_config
    dependency is needed at student training time) and reuses its pose
    math for windowing / ego-frame conversions, then strips out
    everything the student doesn't consume (multi-camera replication,
    pseudo-multiview, temporal stacks).

    Args:
        root_dir: split directory (``alpalite-dataset/indoor_driving/train``
            etc.).
        image_size: output square resolution for the student vision encoder.
        history_num_steps: T_hist consumed by the student (must be <= the
            underlying dataset's ``NUM_HISTORY_STEPS``).
        teacher_targets_npz: optional path to a precomputed teacher-targets
            cache.
        max_samples: optional truncation for smoke runs.
    """

    def __init__(
        self,
        root_dir: str | Path,
        image_size: int,
        history_num_steps: int,
        teacher_targets_npz: str | Path | None = None,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        self._base = IndoorDrivingDataset(
            root_dir,
            model_config=None,
            vla_preprocess_args=None,
            pseudo_multiview=False,
            max_samples=max_samples,
        )
        if history_num_steps > IndoorDrivingDataset.NUM_HISTORY_STEPS:
            raise ValueError(
                f"history_num_steps={history_num_steps} exceeds base dataset "
                f"NUM_HISTORY_STEPS={IndoorDrivingDataset.NUM_HISTORY_STEPS}"
            )
        self.image_size = int(image_size)
        self.history_num_steps = int(history_num_steps)

        # Teacher targets (optional).
        self._teacher_indices: np.ndarray | None = None
        self._teacher_pred_xyz: np.ndarray | None = None
        self._teacher_lookup: dict[int, int] | None = None
        if teacher_targets_npz is not None:
            p = Path(teacher_targets_npz)
            if p.exists():
                npz = np.load(str(p))
                idx = npz["indices"].astype(np.int64)
                pred = npz["pred_xyz"].astype(np.float32)
                if pred.ndim != 4 or pred.shape[0] != idx.shape[0]:
                    raise ValueError(
                        f"teacher targets in {p} have inconsistent shapes: "
                        f"indices={idx.shape}, pred_xyz={pred.shape}"
                    )
                self._teacher_indices = idx
                self._teacher_pred_xyz = pred
                self._teacher_lookup = {int(s): int(r) for r, s in enumerate(idx)}
            else:
                # Soft-fail so dataset can be constructed before targets exist
                # (e.g., for the teacher-target-generation script itself).
                pass

    def __len__(self) -> int:
        return len(self._base)

    @property
    def dt(self) -> float:
        return self._base.dt

    @property
    def num_future_steps(self) -> int:
        return IndoorDrivingDataset.NUM_FUTURE_STEPS

    def has_teacher_targets(self) -> bool:
        return self._teacher_indices is not None

    def _load_current_frame(self, base_i: int) -> torch.Tensor:
        img_path = self._base.images_dir / self._base._image_names[base_i]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"cv2.imread failed for {img_path}")
        return _preprocess_frame(bgr, self.image_size)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)

        # Underlying frame index into the action stream (anchor of the
        # history/future window). `IndoorDrivingDataset._lo` accounts for
        # the longest required leading context.
        base_i = self._base._lo + idx

        ego = self._base._build_ego_tensors(base_i)
        # Strip the leading n_traj_group=1 axis added by _build_ego_tensors.
        ego_hist_xyz = ego["ego_history_xyz"][0]   # (T_hist_full, 3)
        ego_hist_rot = ego["ego_history_rot"][0]   # (T_hist_full, 3, 3)
        ego_fut_xyz = ego["ego_future_xyz"][0]     # (T_future, 3)
        ego_fut_rot = ego["ego_future_rot"][0]

        # Slice to the student's shorter history window (keep the last
        # `history_num_steps`, which are the most-recent steps anchored at
        # the current ego pose).
        if ego_hist_xyz.shape[0] > self.history_num_steps:
            ego_hist_xyz = ego_hist_xyz[-self.history_num_steps :]
            ego_hist_rot = ego_hist_rot[-self.history_num_steps :]

        image = self._load_current_frame(base_i)

        sample: dict[str, Any] = {
            "image": image,
            "ego_history_xyz": ego_hist_xyz,
            "ego_history_rot": ego_hist_rot,
            "ego_future_xyz": ego_fut_xyz,
            "ego_future_rot": ego_fut_rot,
            "sample_index": torch.tensor(idx, dtype=torch.long),
        }

        if self._teacher_lookup is not None and idx in self._teacher_lookup:
            row = self._teacher_lookup[idx]
            sample["teacher_pred_xyz"] = torch.from_numpy(
                self._teacher_pred_xyz[row].copy()
            )
            sample["has_teacher"] = torch.tensor(True)
        else:
            # Place a zero placeholder so the default collate produces a
            # uniform batch shape; the trainer reads `has_teacher` and
            # masks the KD loss accordingly.
            T = self.num_future_steps
            sample["teacher_pred_xyz"] = torch.zeros(
                (6, T, 3), dtype=torch.float32
            )
            sample["has_teacher"] = torch.tensor(False)

        return sample


def student_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Default collate is fine for tensors; this just stacks everything."""
    keys = batch[0].keys()
    out: dict[str, Any] = {}
    for k in keys:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals, dim=0)
        else:
            out[k] = vals
    return out
