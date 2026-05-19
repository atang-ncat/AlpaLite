"""Single-frame inference demo using either onnxruntime or a built TRT engine.

This is the smallest possible end-to-end test you can run on the Jetson
to confirm that:

  1. The exported model loads cleanly under the runtime you intend to use
  2. Image preprocessing on the Orin matches what we trained on
  3. The trajectory output is in the expected (6, 64, 3) shape

It does **not** integrate with ROS — wire your camera / odometry topics
into the `image_bgr`, `ego_history_xyz`, `ego_history_rot` slots below.

Usage:

    # onnxruntime (works on any machine):
    python infer_demo.py --image sample.jpg

    # TensorRT (Jetson):
    python infer_demo.py --image sample.jpg --backend trt \\
        --engine student_v1_checkpoint-6000.fp16.engine
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_image(bgr: np.ndarray, image_size: int) -> np.ndarray:
    """Match `StudentDataset._preprocess_frame` exactly.

    Returns float32 (1, 3, H, W) RGB, ImageNet-normalized.
    """
    h, w = bgr.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    bgr = bgr[y0 : y0 + s, x0 : x0 + s]
    bgr = cv2.resize(bgr, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    chw = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    chw = (chw - _IMAGENET_MEAN) / _IMAGENET_STD
    return chw[np.newaxis]  # (1, 3, H, W)


def make_dummy_history(history_num_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Zero-displacement, identity-orientation history.

    In production, fill these from your odometry / IMU buffer.
    """
    xyz = np.zeros((1, history_num_steps, 3), dtype=np.float32)
    rot = np.tile(np.eye(3, dtype=np.float32), (1, history_num_steps, 1, 1))
    return xyz, rot


def run_onnxruntime(
    onnx_path: Path,
    image: np.ndarray,
    ego_xyz: np.ndarray,
    ego_rot: np.ndarray,
) -> np.ndarray:
    import onnxruntime as ort

    providers = []
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    print(f"  ort providers: {providers}")
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    inputs = {
        "image":           image,
        "ego_history_xyz": ego_xyz,
        "ego_history_rot": ego_rot,
    }
    # Warm up to amortize first-call CUDA kernel selection cost.
    for _ in range(3):
        sess.run(["pred_xyz"], inputs)
    t0 = time.time()
    n_iters = 20
    for _ in range(n_iters):
        (pred,) = sess.run(["pred_xyz"], inputs)
    avg_ms = (time.time() - t0) * 1000.0 / n_iters
    print(f"  ort avg latency: {avg_ms:.2f} ms over {n_iters} runs")
    return pred


def run_tensorrt(
    engine_path: Path,
    image: np.ndarray,
    ego_xyz: np.ndarray,
    ego_rot: np.ndarray,
) -> np.ndarray:
    """Minimal TensorRT runtime path. Requires pycuda + tensorrt installed
    on the Orin (both come with JetPack).
    """
    import tensorrt as trt
    import pycuda.autoinit  # noqa: F401  (auto-creates CUDA context)
    import pycuda.driver as cuda

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with engine_path.open("rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize {engine_path}")
    context = engine.create_execution_context()

    inputs_np = {
        "image":           np.ascontiguousarray(image),
        "ego_history_xyz": np.ascontiguousarray(ego_xyz),
        "ego_history_rot": np.ascontiguousarray(ego_rot),
    }

    bindings = [0] * engine.num_io_tensors
    device_buffers: dict[str, "cuda.DeviceAllocation"] = {}
    output_shape: tuple[int, ...] | None = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            arr = inputs_np[name]
            context.set_input_shape(name, arr.shape)
            buf = cuda.mem_alloc(arr.nbytes)
            cuda.memcpy_htod(buf, arr)
            bindings[i] = int(buf)
            device_buffers[name] = buf
        else:
            shape = tuple(context.get_tensor_shape(name))
            dtype = trt.nptype(engine.get_tensor_dtype(name))
            nbytes = int(np.prod(shape) * np.dtype(dtype).itemsize)
            buf = cuda.mem_alloc(nbytes)
            bindings[i] = int(buf)
            device_buffers[name] = buf
            output_shape = shape

    for _ in range(3):
        context.execute_v2(bindings)
    cuda.Context.synchronize()
    t0 = time.time()
    n_iters = 50
    for _ in range(n_iters):
        context.execute_v2(bindings)
    cuda.Context.synchronize()
    avg_ms = (time.time() - t0) * 1000.0 / n_iters
    print(f"  trt avg latency: {avg_ms:.2f} ms over {n_iters} runs")

    out_host = np.empty(output_shape, dtype=np.float32)
    cuda.memcpy_dtoh(out_host, device_buffers["pred_xyz"])
    return out_host


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="student_config.json")
    p.add_argument("--image", required=True, help="Path to a sample BGR JPEG/PNG.")
    p.add_argument("--backend", choices=["onnxruntime", "trt"], default="onnxruntime")
    p.add_argument("--onnx", default=None, help="ONNX file (default: from config).")
    p.add_argument("--engine", default=None, help="TRT engine file (required for trt).")
    args = p.parse_args()

    here = Path(__file__).parent
    cfg_path = here / args.config if not Path(args.config).is_absolute() else Path(args.config)
    with cfg_path.open() as f:
        schema = json.load(f)

    image_size = schema["inputs"]["image"]["shape"][-1]
    history_num_steps = schema["inputs"]["ego_history_xyz"]["shape"][1]

    print(f"Loading image:        {args.image}")
    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(args.image)
    print(f"  source resolution:  {bgr.shape[1]}x{bgr.shape[0]} (W x H)")
    image = preprocess_image(bgr, image_size)
    ego_xyz, ego_rot = make_dummy_history(history_num_steps)
    print(f"  preprocessed image: {image.shape}  dtype={image.dtype}")
    print(f"  ego_history_xyz:    {ego_xyz.shape}  (zeros — fill from odometry in prod)")
    print(f"  ego_history_rot:    {ego_rot.shape}  (identity — fill from odometry in prod)")
    print()

    print(f"Backend: {args.backend}")
    if args.backend == "onnxruntime":
        onnx_path = Path(args.onnx) if args.onnx else here / schema["onnx_file"]
        pred = run_onnxruntime(onnx_path, image, ego_xyz, ego_rot)
    else:
        if not args.engine:
            raise ValueError("--engine is required for the trt backend")
        pred = run_tensorrt(Path(args.engine), image, ego_xyz, ego_rot)
    print()

    print(f"pred_xyz: shape={pred.shape}  dtype={pred.dtype}  finite={np.isfinite(pred).all()}")
    K, T, _ = pred.shape[1], pred.shape[2], pred.shape[3]
    print(f"  K candidates: {K}   horizon: {T} steps @ 10 Hz = {T * 0.1:.1f} s")
    for k in range(K):
        end = pred[0, k, -1]
        norm = float(np.linalg.norm(end[:2]))
        print(f"  query {k}: endpoint=({end[0]:+.2f}, {end[1]:+.2f}, {end[2]:+.2f}) m  |xy|={norm:.2f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
