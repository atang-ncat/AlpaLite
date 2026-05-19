#!/usr/bin/env bash
# Convert the exported student ONNX into a serialized TensorRT engine on the
# Jetson AGX Orin. Run this *on the Orin* (TRT is platform-specific).
#
# Prerequisites on the Orin:
#   - JetPack 6.0+  (ships with TensorRT 8.6 / 10.x)
#   - trtexec on PATH (/usr/src/tensorrt/bin/trtexec by default)
#   - 8+ GB free RAM during the build (DINOv2 fusion is RAM-heavy)
#
# Usage:
#   bash build_trt_engine.sh fp16            # default, recommended first build
#   bash build_trt_engine.sh int8            # smaller + faster, needs calibration
#   bash build_trt_engine.sh fp32            # debug / numerical-equivalence baseline
#
# Outputs:
#   student_v1_checkpoint-6000.<precision>.engine

set -euo pipefail

PRECISION="${1:-fp16}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ONNX_FILE="student_v1_checkpoint-6000.onnx"
ENGINE_OUT="student_v1_checkpoint-6000.${PRECISION}.engine"

if [ ! -f "$ONNX_FILE" ]; then
  echo "ERROR: $ONNX_FILE not found in $SCRIPT_DIR" >&2
  exit 1
fi

TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
if [ ! -x "$TRTEXEC" ]; then
  TRTEXEC="$(command -v trtexec || true)"
fi
if [ -z "$TRTEXEC" ] || [ ! -x "$TRTEXEC" ]; then
  echo "ERROR: trtexec not found. Set TRTEXEC=/path/to/trtexec." >&2
  exit 1
fi
echo "Using trtexec: $TRTEXEC"
echo "Precision:     $PRECISION"
echo "Input:         $ONNX_FILE"
echo "Output:        $ENGINE_OUT"
echo ""

# Fixed input shapes baked from student_config.json. The student only runs
# at batch=1 in the closed-loop control loop, but we keep min/opt/max to
# 1 for now so TRT picks the smallest, lowest-latency kernels.
SHAPE_ARGS=(
  --minShapes=image:1x3x224x224,ego_history_xyz:1x12x3,ego_history_rot:1x12x3x3
  --optShapes=image:1x3x224x224,ego_history_xyz:1x12x3,ego_history_rot:1x12x3x3
  --maxShapes=image:1x3x224x224,ego_history_xyz:1x12x3,ego_history_rot:1x12x3x3
)

PRECISION_ARGS=()
case "$PRECISION" in
  fp32) ;;
  fp16) PRECISION_ARGS+=( --fp16 ) ;;
  int8)
    PRECISION_ARGS+=( --int8 --fp16 )
    if [ -f "calibration_cache.bin" ]; then
      PRECISION_ARGS+=( --calib=calibration_cache.bin )
      echo "Found calibration_cache.bin — using it."
    else
      echo "WARNING: no calibration_cache.bin. trtexec will fall back to random"
      echo "         calibration data which usually destroys INT8 accuracy. Generate"
      echo "         a proper cache by running int8_calibrate.py first."
    fi
    ;;
  *) echo "Unknown precision: $PRECISION (expected fp32|fp16|int8)"; exit 1 ;;
esac

"$TRTEXEC" \
  --onnx="$ONNX_FILE" \
  --saveEngine="$ENGINE_OUT" \
  --memPoolSize=workspace:4096 \
  "${SHAPE_ARGS[@]}" \
  "${PRECISION_ARGS[@]}" \
  --skipInference

echo ""
echo "Engine written to $ENGINE_OUT"
ls -la "$ENGINE_OUT"
echo ""
echo "Benchmark with:"
echo "  $TRTEXEC --loadEngine=$ENGINE_OUT --warmUp=200 --duration=10 --useSpinWait"
