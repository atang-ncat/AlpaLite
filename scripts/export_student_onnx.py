"""Export a trained AlpaLite student checkpoint to ONNX, then verify the
ONNX runtime produces numerically-equivalent outputs to PyTorch.

Output is a *self-contained* ONNX graph: DINOv2 weights, history MLP,
fusion transformer, and trajectory head are all baked in. The Jetson
side needs nothing from this repo at runtime other than the .onnx file
and the small `student_config.json` describing the input schema.

Usage:

    python scripts/export_student_onnx.py \\
        --config configs/distillation/distill.yaml \\
        --checkpoint checkpoints/student_v1/checkpoint-6000 \\
        --output-dir deploy/jetson \\
        --opset 17

The verification step runs both PyTorch and onnxruntime on a small
batch of real val samples and asserts the max absolute output diff is
below the tolerance (default 1e-3). Differences above 1e-2 should be
investigated — they typically indicate an unsupported op fell back to
a numerically-different ONNX implementation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from alpalite.distillation.dataset import StudentDataset
from alpalite.distillation.student_model import (
    StudentConfig,
    build_student,
    load_student_checkpoint,
)


def _build_example_inputs(
    cfg: StudentConfig, batch: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plausibly-distributed dummy inputs for tracing the model."""
    image = torch.randn(batch, 3, cfg.image_size, cfg.image_size, device=device)
    ego_history_xyz = torch.randn(batch, cfg.history_num_steps, 3, device=device)
    # Random rotation matrices: identity + small noise. ONNX export only
    # needs valid shapes/dtypes, not strict orthonormality.
    ego_history_rot = torch.eye(3, device=device).expand(
        batch, cfg.history_num_steps, 3, 3
    ).clone()
    return image, ego_history_xyz, ego_history_rot


def _real_inputs_from_val(
    cfg: StudentConfig, batch: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pull a small batch from the val set for the numerical-equivalence test.

    Real images exercise DINOv2's attention masks and pos-enc paths that
    random inputs may not (especially edge artefacts in pos embeddings).
    """
    ds = StudentDataset(
        cfg.val_dir,
        image_size=cfg.image_size,
        history_num_steps=cfg.history_num_steps,
        teacher_targets_npz=None,
        max_samples=batch,
    )
    samples = [ds[i] for i in range(min(batch, len(ds)))]
    image = torch.stack([s["image"] for s in samples], dim=0).to(device)
    ego_hist_xyz = torch.stack([s["ego_history_xyz"] for s in samples], dim=0).to(device)
    ego_hist_rot = torch.stack([s["ego_history_rot"] for s in samples], dim=0).to(device)
    return image, ego_hist_xyz, ego_hist_rot


class _ExportableStudent(torch.nn.Module):
    """Thin wrapper that turns AlpaLiteStudent's dict return into a tensor.

    ONNX export with dict outputs is supported but consumers (TensorRT
    converters in particular) prefer a flat tensor signature. We also
    accept positional args here, again for export-friendliness.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        image: torch.Tensor,
        ego_history_xyz: torch.Tensor,
        ego_history_rot: torch.Tensor,
    ) -> torch.Tensor:
        out = self.model(
            image=image,
            ego_history_xyz=ego_history_xyz,
            ego_history_rot=ego_history_rot,
        )
        return out["pred_xyz"]


def main() -> int:
    p = argparse.ArgumentParser(description="Export student to ONNX + verify.")
    p.add_argument("--config", default="configs/distillation/distill.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", default="deploy/jetson")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--verify-batch", type=int, default=4)
    p.add_argument("--tol", type=float, default=1e-3,
                   help="Max abs diff tolerance for PyTorch<->ONNX check.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--no-real-inputs", action="store_true",
        help="Use random inputs for verification (skips loading val set).",
    )
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = StudentConfig.from_yaml(args.config)
    ckpt_dir = Path(args.checkpoint)
    ckpt_name = ckpt_dir.name  # e.g. "checkpoint-6000"
    onnx_path = out_dir / f"student_v1_{ckpt_name}.onnx"

    print("=" * 78)
    print(f"AlpaLite student ONNX export")
    print("=" * 78)
    print(f"  config:      {args.config}")
    print(f"  checkpoint:  {ckpt_dir}")
    print(f"  output:      {onnx_path}")
    print(f"  opset:       {args.opset}")
    print(f"  device:      {device}")
    print(f"  verify_bs:   {args.verify_batch}")
    print(f"  tol:         {args.tol}")
    print()

    print("Building student + loading checkpoint…")
    model = build_student(cfg)
    state = torch.load(ckpt_dir / "model.pt", map_location=device)
    missing, unexpected = load_student_checkpoint(model, state, strict=True)
    if missing or unexpected:
        print(f"  WARN load: missing={missing}, unexpected={unexpected}")
    model = model.to(device).eval()
    wrapped = _ExportableStudent(model).to(device).eval()

    n_total = sum(p.numel() for p in model.parameters())
    print(f"  parameters: {n_total/1e6:.2f} M")
    print()

    print("Preparing verification inputs…")
    if args.no_real_inputs:
        image, ego_h_xyz, ego_h_rot = _build_example_inputs(
            cfg, args.verify_batch, device
        )
        input_source = "random"
    else:
        image, ego_h_xyz, ego_h_rot = _real_inputs_from_val(
            cfg, args.verify_batch, device
        )
        input_source = f"val ({args.verify_batch} real samples)"
    print(f"  source:      {input_source}")
    print(f"  image:       {tuple(image.shape)}  {image.dtype}")
    print(f"  ego_h_xyz:   {tuple(ego_h_xyz.shape)}  {ego_h_xyz.dtype}")
    print(f"  ego_h_rot:   {tuple(ego_h_rot.shape)}  {ego_h_rot.dtype}")
    print()

    # ─── PyTorch reference output ───────────────────────────────────────
    print("Running PyTorch reference forward…")
    with torch.no_grad():
        t0 = time.time()
        pt_out = wrapped(image, ego_h_xyz, ego_h_rot).detach().cpu().numpy()
        pt_ms = (time.time() - t0) * 1000.0
    print(f"  pt output:   shape={pt_out.shape}  dtype={pt_out.dtype}  "
          f"finite={np.isfinite(pt_out).all()}  ({pt_ms:.1f} ms)")
    print()

    # ─── ONNX export ────────────────────────────────────────────────────
    print(f"Exporting to ONNX (opset {args.opset})…")
    dynamic_axes = {
        "image":            {0: "batch"},
        "ego_history_xyz":  {0: "batch"},
        "ego_history_rot":  {0: "batch"},
        "pred_xyz":         {0: "batch"},
    }
    t0 = time.time()
    torch.onnx.export(
        wrapped,
        (image, ego_h_xyz, ego_h_rot),
        str(onnx_path),
        input_names=["image", "ego_history_xyz", "ego_history_rot"],
        output_names=["pred_xyz"],
        opset_version=args.opset,
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )
    export_s = time.time() - t0
    onnx_size_mb = onnx_path.stat().st_size / 1024 / 1024
    print(f"  wrote:       {onnx_path}  ({onnx_size_mb:.1f} MB, {export_s:.1f} s)")
    print()

    # ─── ONNX validation ────────────────────────────────────────────────
    print("Checking ONNX graph…")
    import onnx
    model_onnx = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_onnx)
    n_nodes = len(model_onnx.graph.node)
    print(f"  ok — {n_nodes} nodes, ir_version={model_onnx.ir_version}, "
          f"opset={model_onnx.opset_import[0].version}")
    print()

    # ─── ONNX Runtime numerical equivalence ─────────────────────────────
    print("Running ONNX Runtime forward…")
    import onnxruntime as ort
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    print(f"  providers active: {sess.get_providers()}")
    ort_inputs = {
        "image":           image.detach().cpu().numpy(),
        "ego_history_xyz": ego_h_xyz.detach().cpu().numpy(),
        "ego_history_rot": ego_h_rot.detach().cpu().numpy(),
    }
    t0 = time.time()
    (ort_out,) = sess.run(["pred_xyz"], ort_inputs)
    ort_ms = (time.time() - t0) * 1000.0
    print(f"  ort output:  shape={ort_out.shape}  dtype={ort_out.dtype}  "
          f"finite={np.isfinite(ort_out).all()}  ({ort_ms:.1f} ms)")
    print()

    abs_diff = np.abs(pt_out - ort_out)
    print(f"PyTorch vs ONNX Runtime  (lower is better):")
    print(f"  max  abs diff: {abs_diff.max():.6e}")
    print(f"  mean abs diff: {abs_diff.mean():.6e}")
    print(f"  tolerance:     {args.tol:.1e}")
    ok = abs_diff.max() < args.tol
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    print()

    # ─── Companion config for the Jetson side ───────────────────────────
    schema = {
        "checkpoint":         str(ckpt_dir),
        "model_name":         "alpalite_student_v1",
        "onnx_file":          onnx_path.name,
        "opset":              args.opset,
        "params_M":           round(n_total / 1e6, 2),
        "inputs": {
            "image": {
                "shape":     [None, 3, cfg.image_size, cfg.image_size],
                "dtype":     "float32",
                "layout":    "NCHW",
                "color":     "RGB",
                "preprocess": {
                    "center_crop": "square (min side)",
                    "resize_to":   cfg.image_size,
                    "scale":       "uint8 / 255.0",
                    "mean_rgb":    [0.485, 0.456, 0.406],
                    "std_rgb":     [0.229, 0.224, 0.225],
                },
            },
            "ego_history_xyz": {
                "shape": [None, cfg.history_num_steps, 3],
                "dtype": "float32",
                "frame": "ego (current pose at index -1)",
                "units": "meters",
            },
            "ego_history_rot": {
                "shape": [None, cfg.history_num_steps, 3, 3],
                "dtype": "float32",
                "frame": "ego (rotation matrix per step)",
            },
        },
        "outputs": {
            "pred_xyz": {
                "shape":      [None, cfg.num_queries, cfg.traj_num_future_steps, 3],
                "dtype":      "float32",
                "frame":      "ego",
                "units":      "meters",
                "num_queries": cfg.num_queries,
                "horizon_s":   round(cfg.traj_num_future_steps * 0.1, 2),
                "dt_s":        0.1,
            },
        },
        "timing": {
            "sample_rate_hz": 10,
            "history_s":      round(cfg.history_num_steps * 0.1, 2),
            "future_s":       round(cfg.traj_num_future_steps * 0.1, 2),
        },
        "verification": {
            "input_source":   input_source,
            "verify_batch":   args.verify_batch,
            "max_abs_diff":   float(abs_diff.max()),
            "mean_abs_diff":  float(abs_diff.mean()),
            "tolerance":      args.tol,
            "passed":         bool(ok),
            "pytorch_ms":     round(pt_ms, 2),
            "onnxruntime_ms": round(ort_ms, 2),
        },
        "student_config": asdict(cfg),
    }
    schema_path = out_dir / "student_config.json"
    with schema_path.open("w") as f:
        json.dump(schema, f, indent=2)
    print(f"Wrote schema -> {schema_path}")
    print()

    if not ok:
        print("ERROR: numerical mismatch exceeds tolerance. "
              "Re-run with a different opset or investigate the unsupported op.")
        return 2
    print("Export complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
