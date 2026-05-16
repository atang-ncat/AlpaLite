"""ADE/FDE metrics for trajectory prediction.

Conventions:
  * pred_xyz: predicted ego-frame waypoints, shape (..., K, T, 3) where K is
    the number of candidate trajectories per scene and T is the number of
    timesteps.
  * gt_xyz:  ground-truth ego-frame waypoints, shape (T, 3).
  * Distances are computed in 2D (XY plane); Z is mostly ~0 for ground
    robots and including it would conflate sensor noise with planning error.

Metric definitions (Argoverse / Waymo Motion Forecasting style):
  * ADE_K   = mean over t of ||pred_K[t] - gt[t]||                           per candidate
  * FDE_K   = ||pred_K[T-1] - gt[T-1]||                                      per candidate
  * minADE  = min over K of ADE_K     (best-of-K, the "diversity-aware" metric)
  * meanADE = mean over K of ADE_K    (average sample quality)
  * Same for FDE at the final timestep.

For the AlpaLite teacher we report at multiple horizons (1s, 2s, 3s, full)
since downstream behavior cloning typically only consumes the first ~2s and
is robust to drift further out.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

import numpy as np
import torch


@dataclass
class HorizonMetrics:
    horizon_s: float
    n_steps: int
    min_ade: float
    mean_ade: float
    min_fde: float
    mean_fde: float


def compute_sample_metrics(
    pred_xyz: torch.Tensor,
    gt_xyz: torch.Tensor,
    horizons_s: tuple[float, ...] = (1.0, 2.0, 3.0),
    dt: float = 0.05,
) -> dict[str, float]:
    """Compute per-sample ADE/FDE for K candidates against a single GT.

    Args:
        pred_xyz: (K, T, 3) predicted waypoints, ego frame.
        gt_xyz:   (T, 3)    ground-truth waypoints, ego frame.
        horizons_s: horizons in seconds at which to report ADE/FDE in
            addition to the full-T values.
        dt: seconds between waypoints (1 / sample_rate_hz).

    Returns:
        Flat dict with keys like ``min_ade_full``, ``min_fde_h2.0s`` etc.
        All values are Python floats.
    """
    if pred_xyz.dim() != 3 or pred_xyz.shape[-1] not in (2, 3):
        raise ValueError(f"pred_xyz must be (K, T, 2|3); got {tuple(pred_xyz.shape)}")
    if gt_xyz.dim() != 2 or gt_xyz.shape[-1] not in (2, 3):
        raise ValueError(f"gt_xyz must be (T, 2|3); got {tuple(gt_xyz.shape)}")
    K, T = pred_xyz.shape[0], pred_xyz.shape[1]
    if gt_xyz.shape[0] != T:
        raise ValueError(
            f"pred_xyz T={T} != gt_xyz T={gt_xyz.shape[0]}"
        )

    pred_xy = pred_xyz[..., :2].float()
    gt_xy = gt_xyz[..., :2].float()
    # (K, T)
    dists = (pred_xy - gt_xy[None]).norm(dim=-1)

    out: dict[str, float] = {}

    def _record(suffix: str, n_steps: int) -> None:
        n = max(1, min(n_steps, T))
        ade = dists[:, :n].mean(dim=1)        # (K,)
        fde = dists[:, n - 1]                 # (K,)
        out[f"min_ade_{suffix}"] = float(ade.min())
        out[f"mean_ade_{suffix}"] = float(ade.mean())
        out[f"min_fde_{suffix}"] = float(fde.min())
        out[f"mean_fde_{suffix}"] = float(fde.mean())

    _record("full", T)
    for h in horizons_s:
        _record(f"h{h:.1f}s", int(round(h / dt)))
    return out


def aggregate_dataset_metrics(
    per_sample: list[dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Aggregate per-sample metrics over a dataset.

    For each metric key, reports {mean, p50, p90, p95, max, n}.
    """
    if not per_sample:
        return {}
    keys = sorted(per_sample[0].keys())
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        values = [s[k] for s in per_sample if k in s and not np.isnan(s[k])]
        if not values:
            continue
        arr = np.asarray(values, dtype=np.float64)
        out[k] = {
            "mean": float(mean(values)),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
            "n": int(arr.size),
        }
    return out


def format_summary(
    aggregated: dict[str, dict[str, float]],
    horizons_s: tuple[float, ...] = (1.0, 2.0, 3.0),
) -> str:
    """Pretty-print a summary table covering the most informative metrics."""
    suffixes = [f"h{h:.1f}s" for h in horizons_s] + ["full"]
    lines: list[str] = []
    lines.append(
        "Horizon |  minADE  meanADE  |  minFDE  meanFDE   (mean over val set, meters)"
    )
    lines.append("-" * 80)
    for sfx in suffixes:
        row_keys = [
            f"min_ade_{sfx}", f"mean_ade_{sfx}",
            f"min_fde_{sfx}", f"mean_fde_{sfx}",
        ]
        values = [aggregated.get(k, {}).get("mean", float("nan")) for k in row_keys]
        label = sfx.replace("h", "").replace("s", " s") if sfx != "full" else "full   "
        lines.append(
            f"{label:>7} | "
            f"{values[0]:7.3f}  {values[1]:7.3f}  | "
            f"{values[2]:7.3f}  {values[3]:7.3f}"
        )
    lines.append("")
    lines.append("Distribution of minADE_full across the val set:")
    if "min_ade_full" in aggregated:
        d = aggregated["min_ade_full"]
        lines.append(
            f"  n={d['n']:<3d}  mean={d['mean']:.3f}  "
            f"p50={d['p50']:.3f}  p90={d['p90']:.3f}  "
            f"p95={d['p95']:.3f}  max={d['max']:.3f}"
        )
    return "\n".join(lines)
