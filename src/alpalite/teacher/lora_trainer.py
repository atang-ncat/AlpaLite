"""Placeholder: LoRA fine-tuning trainer for Alpamayo-R1.

Wraps NVlabs' official SFT scripts with AlpaLite-specific configuration:
  - LoRA config: rank=32, alpha=64 on attention+MLP layers
  - Single-camera input via InputAdapter
  - Custom indoor driving dataset
  - DeepSpeed ZeRO-2 for memory efficiency

TODO: Implement once Phase 0 feasibility test passes.
"""
