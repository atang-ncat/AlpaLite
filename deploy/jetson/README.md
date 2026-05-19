# AlpaLite Student — Jetson AGX Orin deployment package

Everything you need to bring the trained student onto the Jetson and run it in
the indoor driving loop. This bundle is self-contained: the ONNX file has all
weights baked in (DINOv2 vision encoder + fusion transformer + trajectory
head), so the Jetson side does not need to clone the training repo.

## What's in this directory

| File | In git? | Purpose |
|---|---|---|
| `student_v1_checkpoint-6000.onnx` | **no** (build artifact, 114 MB, exceeds GitHub limit) | Trained student model, ONNX opset 17. Regenerate from a checkpoint with `python scripts/export_student_onnx.py` (see below). |
| `student_config.json` | yes | Input/output schema, preprocessing constants, and the verification report from the most recent export. Do not hand-edit — the export script regenerates it. |
| `build_trt_engine.sh` | yes | Converts the ONNX to a serialized TensorRT engine via `trtexec`. Run **on the Orin**. |
| `infer_demo.py` | yes | Minimal end-to-end inference test (onnxruntime or TRT) on a single image. Use this to validate the install before wiring into ROS / the control loop. |
| `requirements_jetson.txt` | yes | Python deps for `infer_demo.py`. Production via the C++ TRT runtime needs none of these. |

### Regenerating the ONNX

From the project root on the workstation:

```bash
source .venv/bin/activate
python scripts/export_student_onnx.py \
    --config configs/distillation/distill.yaml \
    --checkpoint checkpoints/student_v1/checkpoint-6000 \
    --output-dir deploy/jetson \
    --opset 17 \
    --tol 5e-2
```

This rewrites the `.onnx` and `student_config.json` files in this directory.
The numerical equivalence check (PyTorch ↔ onnxruntime) runs at the end of the
export — if it fails, do not deploy.

## Workstation-side notes (already done — for reference)

- Trained: 30 epochs DDP on 4×RTX 6000 Ada, ~17 min wall time.
- Best checkpoint by `minFDE @ 6.4s`: step 6000 (0.39 m on val).
- Open-loop val: `minADE_full = 0.16 m`, `minFDE_full = 0.39 m` on 3,381 samples.
- ONNX export: opset 17, max abs diff vs PyTorch = 1.16e-2, mean = 6.4e-4 (PASS).

## Jetson-side workflow

### 0. Prerequisites

- JetPack 6.0+ (TensorRT ≥ 8.6 and CUDA toolkit on PATH)
- `trtexec` reachable at `/usr/src/tensorrt/bin/trtexec` (override with `TRTEXEC=...`)
- ~8 GB free RAM during the engine build (it's a transient peak; the runtime needs ~250 MB)

### 1. Copy the bundle

From your workstation:

```bash
scp -r deploy/jetson user@<orin-ip>:~/alpalite-student
```

On the Orin:

```bash
cd ~/alpalite-student
ls -la
```

### 2. Build a TensorRT engine

Start with FP16. It's the right default — usually ~3× faster than FP32 with no
measurable accuracy regression for this model.

```bash
bash build_trt_engine.sh fp16
# -> student_v1_checkpoint-6000.fp16.engine
```

Benchmark it:

```bash
trtexec --loadEngine=student_v1_checkpoint-6000.fp16.engine \
        --warmUp=200 --duration=10 --useSpinWait
```

Look at `Latency: mean = X ms` in the output. Anything ≤ 50 ms means you have
≥ 20 Hz of headroom, which is comfortable for a 10 Hz control loop.

To try INT8 later (smaller, faster, but needs calibration to preserve accuracy):

```bash
# Without calibration → unsafe accuracy. Build a calibration cache from
# representative val images first (script not included here — TODO for
# the next milestone).
bash build_trt_engine.sh int8
```

### 3. Smoke test with the Python demo

Optional but recommended — it confirms image preprocessing matches training
exactly, before you wire the model into the real control loop.

```bash
python3 -m venv ~/alpalite-venv
source ~/alpalite-venv/bin/activate
pip install -r requirements_jetson.txt

# Pick any forward-camera frame you already have on the Orin
python infer_demo.py --image sample.jpg
# -> prints 6 predicted endpoint candidates in ego XYZ, in meters
```

For the TRT path:

```bash
python infer_demo.py --image sample.jpg --backend trt \
    --engine student_v1_checkpoint-6000.fp16.engine
```

(The TRT path also needs `pip install pycuda tensorrt` — both ship with JetPack;
exposing them to a venv may require `--system-site-packages` when you create
it, or adding `/usr/lib/python3.*/dist-packages` to `PYTHONPATH`.)

### 4. Wire into the closed loop

The model's contract per call:

| Input | Shape | What it is |
|---|---|---|
| `image` | `(1, 3, 224, 224)` float32 | RGB, ImageNet-normalized. `preprocess_image()` in `infer_demo.py` is the reference implementation. |
| `ego_history_xyz` | `(1, 12, 3)` float32 | Last 12 ego positions in **the current ego frame**, units meters. Index `[0,-1,:]` is the present (typically `0, 0, 0`). |
| `ego_history_rot` | `(1, 12, 3, 3)` float32 | Same 12 timestamps, as rotation matrices in the current ego frame. Identity at `[0,-1]`. |

Output:

| Output | Shape | What it is |
|---|---|---|
| `pred_xyz` | `(1, 6, 64, 3)` float32 | 6 candidate trajectories × 64 future timesteps × `(x, y, z)` in meters, in the **current ego frame**, at 10 Hz (so 6.4 s of look-ahead). |

For your PID controller, you most likely want a single trajectory. Pick query
0 by default; the queries are nearly mode-collapsed in v1, so the choice
matters less than it would for a diverse-output planner.

Typical loop on the Orin:

```python
# Pseudocode — adapt to your ROS node / control loop
while True:
    bgr = read_camera_frame()
    image = preprocess_image(bgr, image_size=224)          # (1, 3, 224, 224)
    ego_xyz, ego_rot = roll_ego_buffer_into_current_frame()  # (1, 12, 3), (1, 12, 3, 3)

    pred = run_engine(image, ego_xyz, ego_rot)             # (1, 6, 64, 3)
    trajectory_ego = pred[0, 0]                            # (64, 3) — pick query 0

    # PID consumes the first ~10–20 waypoints (1–2 s ahead)
    target_waypoint = trajectory_ego[lookahead_index]
    pid_step(target_waypoint, current_state)
```

## Deployment safety checklist

Numbers from the workstation val set look excellent but only cover
same-distribution data. Before any unsupervised operation:

- [ ] Stage A: offline ORT vs TRT vs PyTorch numerical equivalence on `val.npz` images
- [ ] Stage B: TRT FP16 latency on Orin ≤ 50 ms (sanity), no INT8 accuracy regression
- [ ] Stage C: stationary live-camera test, robot wheels off the ground or e-stop in hand, log predictions for 10+ minutes
- [ ] Stage D: low-speed (< 0.5 m/s) drive in an empty hallway, kill switch active
- [ ] Stage E: compare student vs teacher predictions live for the same scenes
- [ ] Stage F: gradually add complexity (people, obstacles, varied lighting)
- [ ] Stage G: unsupervised operation — only after weeks of D–F without near-misses

A simple runtime guard helps catch obvious model failures: reject any
predicted trajectory whose first-second velocity exceeds the robot's
physical max (e.g. 2 m/s in the linear axis, 1.5 rad/s in yaw) and fall
back to a safe behavior. The model has no uncertainty output, so this
filter is the cheapest path to a "did something go wrong" signal.

## Known limitations of student v1

1. **Mode collapse across the 6 queries** — they're all near-copies of each
   other, so there's no real contingency planning. Fine for PID, bad for any
   future MPC / multi-hypothesis planner.
2. **No uncertainty signal** — you cannot detect "the model is out of
   distribution" at runtime without an external monitor.
3. **Trained on a single environment + lighting condition** — generalization
   to a different time of day, different camera, or a different building is
   completely unverified.
4. **No INT8 calibration shipped yet** — the `int8` option in
   `build_trt_engine.sh` is a placeholder; building it without a calibration
   cache will use random tensors and destroy accuracy.

Files generated by this README's pipeline (engines, calibration caches,
benchmark logs) belong on the Orin, not in this git repo. The repo only
keeps the ONNX + config so the deploy artifact is reproducible from a
specific checkpoint.
