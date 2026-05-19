# AlpaLite VLA

**Distilling NVIDIA Alpamayo-R1 for Real-Time Indoor Robotics on Jetson AGX Orin**

AlpaLite bridges the gap between high-level reasoning and real-time indoor robotics by distilling knowledge from NVIDIA's Alpamayo-R1 (10B parameter VLA) into a compact student model capable of operating on the Jetson AGX Orin 64GB.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    AlpaLite Pipeline                            │
│                                                                 │
│  Phase 1: Teacher Adaptation (A6000)                           │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────────┐     │
│  │ Single   │───▶│ Input        │───▶│ Alpamayo-R1 10B   │     │
│  │ Camera   │    │ Adapter      │    │ + LoRA Fine-tune  │     │
│  └──────────┘    └──────────────┘    └───────────────────┘     │
│                                              │                  │
│  Phase 2: Knowledge Distillation             ▼                  │
│  ┌───────────────────────────────────────────────────┐         │
│  │  Teacher generates: CoC reasoning + trajectories  │         │
│  │  Student learns:    actions + reasoning traces    │         │
│  │  Architecture:      SigLIP + Qwen2 (≤1B params)  │         │
│  └───────────────────────────────────────────────────┘         │
│                              │                                  │
│  Phase 3: Deployment (Orin)  ▼                                  │
│  ┌─────────────────────────────────────────────┐               │
│  │  Hierarchical Control                       │               │
│  │  ├── VLA Reasoning Module (3-5 Hz)          │               │
│  │  ├── Reactive Controller (50 Hz)            │               │
│  │  ├── IMU Stabilization                      │               │
│  │  └── RPLidar AEB Safety Layer (10 Hz)       │               │
│  └─────────────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────────────┘
```

## Key Innovation

AlpaLite adapts a **multi-camera autonomous driving VLA** for **single-camera indoor robotics** through:

1. **Input Adapter**: Transforms single-camera input into the multi-view format expected by Alpamayo via crop-and-shift perspective simulation
2. **Chain-of-Causation Distillation**: Transfers not just actions but the teacher's *reasoning traces*, producing a student that explains its decisions
3. **Hierarchical Control**: Combines slow VLA reasoning (3-5 Hz) with fast reactive control (50 Hz) for real-time operation on edge hardware

## Hardware Requirements

| Component | Phase 1 & 2 (Training) | Phase 3 (Deployment) |
|-----------|------------------------|---------------------|
| **GPU** | NVIDIA RTX A6000 (48GB) | Jetson AGX Orin 64GB |
| **Camera** | Forward-facing RGB | Forward-facing RGB |
| **IMU** | For egomotion estimation | Heading stabilization |
| **LiDAR** | — | RPLidar A3 (AEB only) |

## Project Structure

```
AlpaLite/
├── configs/              # Configuration files for all phases
├── docs/                 # Architecture & deployment documentation
├── notebooks/            # Jupyter notebooks for exploration
├── scripts/              # Training & inference entry points
├── src/alpalite/         # Core library
│   ├── data/             # Data collection & preprocessing
│   ├── teacher/          # Phase 1: Teacher adaptation
│   ├── distillation/     # Phase 2: Knowledge distillation
│   ├── deployment/       # Phase 3: Orin deployment
│   └── utils/            # Shared utilities
├── checkpoints/          # Model weights (Git LFS — best student + teacher targets only)
├── deploy/jetson/        # Self-contained Jetson AGX Orin deploy bundle (ONNX, TRT scripts)
├── results/              # Curated, version-controlled eval JSONs (val ADE/FDE per phase)
└── tests/                # Unit tests
```

> **Note on weights:** the deployed student model (`checkpoints/student_v1/checkpoint-6000/model.pt`),
> the ONNX (`deploy/jetson/student_v1_checkpoint-6000.onnx`), and the cached teacher val
> predictions (`checkpoints/teacher_r64_e5_targets/val.npz`) are stored via **Git LFS** so a
> fresh clone is immediately usable on the Jetson. Install `git-lfs` before cloning:
> `sudo apt install git-lfs && git lfs install`. Intermediate training checkpoints and the
> 143 MB `train.npz` are not in the repo (regenerable from `scripts/`).

## Quick Start

### Prerequisites

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Clone the repository
git clone git@github.com:atang-ncat/AlpaLite.git
cd AlpaLite

# Set up the environment
uv venv .venv
source .venv/bin/activate
uv sync --active
```

### Phase 0: Feasibility Test

```bash
# Authenticate with HuggingFace (required for gated model access)
pip install -U huggingface_hub
huggingface-cli login

# Run the single-camera feasibility test
python scripts/feasibility_test.py --camera-mode replicate
```

## Phases

### Phase 1: Teacher Domain Adaptation
- LoRA fine-tune Alpamayo-R1 on indoor driving data
- Single-camera input adapter (replicate → crop-and-shift)
- Egomotion estimation from wheel encoders + IMU
- Target: 10,000+ image-action pairs

### Phase 2: Knowledge Distillation
- Extract Chain-of-Causation reasoning traces from teacher
- Train compact student (SigLIP + Qwen2, ≤1B params)
- Action-first decoding with optional reasoning
- Target: 50,000+ distillation examples

### Phase 3: Deployment on Jetson AGX Orin
- TensorRT INT8 optimization
- Hierarchical control (VLA @ 3-5 Hz + reactive @ 50 Hz)
- RPLidar AEB safety layer (independent, 10 Hz)
- Target: >6 Hz VLA inference, <30cm lane deviation

## References

- [Alpamayo-R1 Paper](https://arxiv.org/abs/2511.00088)
- [NVlabs/alpamayo](https://github.com/NVlabs/alpamayo)
- [Alpamayo HuggingFace Model Card](https://huggingface.co/nvidia/Alpamayo-R1-10B)

## License

This project is for academic research purposes. The AlpaLite codebase is released under the MIT License. Note that the Alpamayo-R1 model weights are subject to NVIDIA's [non-commercial license](https://huggingface.co/nvidia/Alpamayo-R1-10B).

## Citation

```bibtex
@misc{alpalite2026,
  title={AlpaLite: Distilling Reasoning VLA Models for Real-Time Indoor Robotics},
  author={Tang, A.},
  year={2026},
  url={https://github.com/atang-ncat/AlpaLite}
}
```
