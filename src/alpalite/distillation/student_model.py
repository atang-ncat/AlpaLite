"""
AlpaLite Student Model Architecture

A compact Vision-Language-Action model designed for:
  - Single forward-facing camera input
  - Real-time inference on Jetson AGX Orin 64GB
  - Action-first decoding with optional Chain-of-Causation reasoning

Architecture:
  Vision Encoder (SigLIP-400M) → Projection → LLM (Qwen2-0.5B/1.5B) → Action Head
                                                                       → Reasoning Decoder (optional)

Target: ≤1B parameters for real-time operation (≤200ms on Orin INT8)
"""

from dataclasses import dataclass, field


@dataclass
class StudentConfig:
    """Configuration for the AlpaLite student model."""

    # Vision encoder
    vision_encoder: str = "google/siglip-so400m-patch14-384"
    vision_freeze_epochs: int = 2  # Freeze vision encoder for first N epochs
    image_size: int = 384  # SigLIP's native resolution

    # Language backbone
    llm_backbone: str = "Qwen/Qwen2-0.5B"  # or "Qwen/Qwen2-1.5B"
    llm_max_length: int = 256  # Max tokens for CoC reasoning

    # Projection layer
    projection_dim: int = 896  # Match Qwen2-0.5B hidden dim

    # Action head
    action_dim: int = 2  # [steering, throttle]
    action_chunk_size: int = 1  # Number of future actions to predict
    action_hidden_dim: int = 256  # MLP hidden dim for action head

    # Reasoning
    enable_reasoning: bool = True  # Generate CoC text at inference
    reasoning_weight: float = 0.3  # Loss weight for reasoning vs. action

    # Training
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    batch_size: int = 32
    num_epochs: int = 50
    gradient_accumulation_steps: int = 4

    # Distillation
    temperature: float = 2.0  # KD temperature
    action_loss_weight: float = 1.0
    feature_distill_weight: float = 0.1

    # IMU integration (optional)
    use_imu: bool = False
    imu_dim: int = 6  # [ax, ay, az, gx, gy, gz]


@dataclass
class StudentModelSpec:
    """Documents the student model architecture for reference.

    This is a specification — the actual nn.Module implementation will be
    built during Phase 2 once the distillation data format is finalized.

    Architecture:
        1. Vision Encoder (SigLIP-400M, ~400M params)
           - Input: RGB image (384, 384, 3)
           - Output: vision features (seq_len, vision_dim)

        2. Projection Layer (Linear, ~1M params)
           - Maps vision_dim → llm_dim

        3. Language Backbone (Qwen2-0.5B, ~500M params)
           - Input: [vision_tokens, prompt_tokens]
           - Output: hidden states (seq_len, llm_dim)

        4. Action Head (MLP, ~0.5M params)
           - Input: last hidden state from LLM
           - Output: (steering, throttle) × action_chunk_size
           - Fires FIRST, before reasoning tokens are generated

        5. Reasoning Decoder (shared LLM, 0 additional params)
           - Autoregressively generates CoC text
           - Can be toggled OFF at inference for max speed

    Total: ~900M parameters (with Qwen2-0.5B)
           ~1.9B parameters (with Qwen2-1.5B)

    Inference modes:
        - FAST:   Vision → Action Head only (~50ms on Orin INT8)
        - FULL:   Vision → Action Head + Reasoning (~200ms on Orin INT8)
    """

    config: StudentConfig = field(default_factory=StudentConfig)

    def describe(self):
        """Print a human-readable architecture summary."""
        cfg = self.config
        print("=" * 60)
        print("AlpaLite Student Model Architecture")
        print("=" * 60)
        print(f"Vision Encoder:  {cfg.vision_encoder}")
        print(f"LLM Backbone:    {cfg.llm_backbone}")
        print(f"Action Dim:      {cfg.action_dim} (steering, throttle)")
        print(f"Action Chunks:   {cfg.action_chunk_size}")
        print(f"Reasoning:       {'Enabled' if cfg.enable_reasoning else 'Disabled'}")
        print(f"IMU Integration: {'Yes' if cfg.use_imu else 'No'}")
        print(f"Image Size:      {cfg.image_size}×{cfg.image_size}")
        print(f"Max Reasoning:   {cfg.llm_max_length} tokens")
        print("=" * 60)


# Convenience function
def get_default_config(size="small"):
    """Get a preset student configuration.

    Args:
        size: 'small' (~900M, Qwen2-0.5B) or 'medium' (~1.9B, Qwen2-1.5B)
    """
    if size == "small":
        return StudentConfig(
            llm_backbone="Qwen/Qwen2-0.5B",
            projection_dim=896,
        )
    elif size == "medium":
        return StudentConfig(
            llm_backbone="Qwen/Qwen2-1.5B",
            projection_dim=1536,
        )
    else:
        raise ValueError(f"Unknown size '{size}'. Use 'small' or 'medium'.")
