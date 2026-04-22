# AlpaLite Architecture

## System Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         AlpaLite System Architecture                     │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ Phase 1: Teacher Domain Adaptation (NVIDIA RTX A6000, 48GB)        │ │
│  │                                                                     │ │
│  │  Single Camera ──► Input Adapter ──► Alpamayo-R1 10B (LoRA)        │ │
│  │  (RGB, 30fps)     (replicate/      ├─ Cosmos-Reason 8.2B backbone  │ │
│  │                    crop-shift)      └─ Diffusion decoder 2.3B       │ │
│  │                                                                     │ │
│  │  Wheel Enc + IMU ──► Egomotion Estimator ──► 16 SE(3) poses @10Hz  │ │
│  │                                                                     │ │
│  │  Trajectory Output ──► Pure Pursuit ──► (steering, throttle)       │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              │                                           │
│                              ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ Phase 2: Knowledge Distillation (A6000)                            │ │
│  │                                                                     │ │
│  │  Teacher generates 50K+ triplets:                                   │ │
│  │    (image, CoC_reasoning_text, trajectory, steering, throttle)      │ │
│  │                                                                     │ │
│  │  Student Architecture (≤1B params):                                 │ │
│  │    SigLIP-400M → Projection → Qwen2-0.5B → Action Head (steer/th) │ │
│  │                                           → CoC Decoder (optional)  │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              │                                           │
│                              ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ Phase 3: Deployment (Jetson AGX Orin 64GB)                         │ │
│  │                                                                     │ │
│  │  ┌─────────────────────────────────────────┐                        │ │
│  │  │ Hierarchical Controller                 │                        │ │
│  │  │                                         │                        │ │
│  │  │  Camera ──► Student VLA (3-5 Hz)        │                        │ │
│  │  │              │ trajectory plan           │                        │ │
│  │  │              ▼                           │                        │ │
│  │  │  IMU ──► Reactive MLP (50 Hz) ──► Motors│                        │ │
│  │  │                                         │                        │ │
│  │  │  RPLidar ──► AEB Safety (10 Hz) ───┘    │                        │ │
│  │  │  Watchdog Timer ───────────────────┘    │                        │ │
│  │  └─────────────────────────────────────────┘                        │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────┘
```

## Key Design Decisions

### Single Camera Adaptation
Alpamayo-R1 was designed for 4 cameras (front-wide, front-tele, cross-left, cross-right).
We handle this through the **Input Adapter** which provides three strategies:
1. **Replicate**: Duplicate single image to all 4 slots (simplest, LoRA compensates)
2. **Crop-Shift**: Simulate multi-view from a wide-angle lens via perspective crops
3. **Single-Channel**: Modify architecture to accept 1 camera (most invasive)

### Action Space Bridge
Alpamayo outputs 64 trajectory waypoints over 6.4s. A Pure Pursuit controller
converts these to (steering, throttle) commands at the robot's control frequency.

### Hierarchical Control
Instead of running the full VLA at high frequency, we separate:
- **Slow reasoning** (VLA @ 3-5 Hz): Generates trajectory plans
- **Fast reaction** (MLP @ 50 Hz): Interpolates between plans using IMU

This achieves real-time responsiveness while preserving reasoning capability.
