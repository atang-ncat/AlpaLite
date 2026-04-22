# Deployment Guide: Jetson AGX Orin 64GB

## Prerequisites

- JetPack 6.x installed
- TensorRT 8.6+ available
- Python 3.10+
- Camera and IMU connected

## Steps

### 1. Export Student Model
```bash
python scripts/export_model.py \
    --checkpoint checkpoints/student_best.pt \
    --format onnx \
    --output exports/alpalite_student.onnx
```

### 2. Build TensorRT Engine
```bash
python scripts/export_model.py \
    --checkpoint exports/alpalite_student.onnx \
    --format tensorrt \
    --precision int8 \
    --calibration-data data/calibration/ \
    --output exports/alpalite_student.engine
```

### 3. Run Inference
```bash
python scripts/run_inference.py \
    --engine exports/alpalite_student.engine \
    --camera /dev/video0 \
    --imu /dev/ttyACM0 \
    --lidar /dev/ttyUSB0 \
    --enable-aeb \
    --enable-reasoning
```

## Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| VLA Inference | >6 Hz | TensorRT INT8, MAXN 60W mode |
| Reactive Control | 50 Hz | MLP on cached features |
| AEB Response | <50 ms | Independent thread |
| Lane Deviation | <30 cm | Average over 10 laps |
