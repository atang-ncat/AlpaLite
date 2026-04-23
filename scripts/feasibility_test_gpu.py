"""Phase 0d: GPU Feasibility Test — Run Alpamayo-R1 on a single indoor image.

Tests:
  1. Can the model load on our GPU?
  2. Does single-camera input (replicated to 4 cameras) produce valid output?
  3. Does the model generate a CoC reasoning trace?
  4. Are the trajectory waypoints valid (not NaN/Inf)?

Usage:
    python scripts/feasibility_test_gpu.py \
        --image alpalite-dataset/indoor_driving/train/images/000100.jpg \
        --gpu 1
"""

import argparse
import sys
import os
import time

import numpy as np
import torch
import cv2


def main():
    parser = argparse.ArgumentParser(description="AlpaLite GPU Feasibility Test")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to a test image from your indoor lab")
    parser.add_argument("--gpu", type=int, default=1,
                        help="GPU index to use (default: 1)")
    parser.add_argument("--model", type=str, default="nvidia/Alpamayo-R1-10B")
    args = parser.parse_args()

    device = f"cuda:{args.gpu}"
    print("=" * 70)
    print("  AlpaLite Phase 0d: GPU Feasibility Test")
    print("=" * 70)
    print(f"  Image:  {args.image}")
    print(f"  Model:  {args.model}")
    print(f"  GPU:    {device}")
    print()

    # ── Step 1: Load and prepare the image ────────────────────────
    print("[1/5] Loading image...")
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"  ✗ Could not load image: {args.image}")
        sys.exit(1)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    print(f"  ✓ Image loaded: {img_rgb.shape} (H, W, C)")

    # Convert to tensor: (C, H, W) uint8
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)  # (3, H, W)
    print(f"  ✓ Tensor shape: {img_tensor.shape}")

    # ── Step 2: Replicate to 4 cameras × 4 frames = 16 frames ───
    print("\n[2/5] Replicating single camera to 4 cameras × 4 frames...")
    # Alpamayo expects: image_frames shape (N_cameras=4, num_frames=4, 3, H, W)
    # Flattened to (16, 3, H, W) for create_message
    num_cameras = 4
    num_frames = 4
    total_frames = num_cameras * num_frames

    # Replicate the single image to all 16 slots
    frames_flat = img_tensor.unsqueeze(0).expand(total_frames, -1, -1, -1)
    print(f"  ✓ Replicated frames shape: {frames_flat.shape} (16, 3, H, W)")

    # ── Step 3: Create fake egomotion (stationary robot) ─────────
    print("\n[3/5] Creating zero egomotion history (stationary)...")
    num_history_steps = 16
    ego_history_xyz = torch.zeros(1, 1, num_history_steps, 3, dtype=torch.float32)
    ego_history_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).unsqueeze(0).unsqueeze(0)
    ego_history_rot = ego_history_rot.expand(1, 1, num_history_steps, 3, 3).clone()
    print(f"  ✓ ego_history_xyz: {ego_history_xyz.shape}")
    print(f"  ✓ ego_history_rot: {ego_history_rot.shape}")

    # ── Step 4: Load the model ───────────────────────────────────
    print(f"\n[4/5] Loading model (this downloads ~22GB on first run)...")
    t_start = time.time()

    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from alpamayo_r1 import helper

    try:
        # Check for flash-attn availability
        try:
            import flash_attn
            print(f"  Using flash-attn {flash_attn.__version__}")
        except ImportError:
            print("  flash-attn not found — attention will be slower")

        # Load model without attn_implementation kwarg (HF validates it
        # against the model class, which doesn't register FA2 support).
        # The Qwen3VL backbone picks up flash-attn automatically when available.
        model = AlpamayoR1.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
        ).to(device)
        t_load = time.time() - t_start
        print(f"  ✓ Model loaded in {t_load:.1f}s")
    except Exception as e:
        print(f"  ✗ Model loading failed: {e}")
        sys.exit(1)

    # Get processor
    processor = helper.get_processor(model.tokenizer)
    print(f"  ✓ Processor ready")

    # ── Step 5: Run inference ────────────────────────────────────
    print(f"\n[5/5] Running inference...")

    # Build message (same format as official test)
    messages = helper.create_message(frames_flat)

    # Tokenize
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
    )

    model_inputs = {
        "tokenized_data": inputs,
        "ego_history_xyz": ego_history_xyz,
        "ego_history_rot": ego_history_rot,
    }
    model_inputs = helper.to_device(model_inputs, device)

    torch.cuda.manual_seed_all(42)
    # Try enabling cuDNN — was failing with cu128 build due to driver mismatch.
    # With cu126 build it should match the system driver 550 (CUDA 12.4 compat).
    try:
        torch.backends.cudnn.enabled = True
        # Warmup cuDNN
        _ = torch.nn.functional.conv2d(
            torch.zeros(1, 3, 4, 4, device=device, dtype=torch.bfloat16),
            torch.zeros(1, 3, 3, 3, device=device, dtype=torch.bfloat16),
            padding=1,
        )
        print("  ✓ cuDNN enabled and working")
    except RuntimeError:
        torch.backends.cudnn.enabled = False
        print("  cuDNN disabled (driver compat workaround)")
    t_start = time.time()

    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                data=model_inputs,
                top_p=0.98,
                temperature=0.6,
                num_traj_samples=1,
                max_generation_length=256,
                return_extra=True,
            )
        t_infer = time.time() - t_start
    except Exception as e:
        print(f"  ✗ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── Results ──────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  RESULTS")
    print("=" * 70)

    # Check trajectory
    pred_np = pred_xyz.cpu().numpy()
    print(f"\n  Trajectory shape: {pred_np.shape}")
    print(f"  Trajectory dtype: {pred_np.dtype}")
    print(f"  Any NaN: {np.isnan(pred_np).any()}")
    print(f"  Any Inf: {np.isinf(pred_np).any()}")

    if not np.isnan(pred_np).any() and not np.isinf(pred_np).any():
        print(f"  ✓ VALID trajectory produced!")
        # Show first few waypoints
        traj = pred_np[0, 0, 0]  # (64, 3) — first sample
        print(f"\n  First 5 waypoints (x, y, z):")
        for i in range(min(5, len(traj))):
            print(f"    t+{(i+1)*0.1:.1f}s: ({traj[i, 0]:+.3f}, {traj[i, 1]:+.3f}, {traj[i, 2]:+.3f})")
        print(f"  ...")
        print(f"    t+6.4s: ({traj[-1, 0]:+.3f}, {traj[-1, 1]:+.3f}, {traj[-1, 2]:+.3f})")

        # Compute total distance
        diffs = np.diff(traj[:, :2], axis=0)
        total_dist = np.sum(np.linalg.norm(diffs, axis=1))
        print(f"\n  Total trajectory distance: {total_dist:.2f}m over 6.4s")
    else:
        print(f"  ✗ INVALID trajectory (NaN or Inf detected)")

    # Chain of Causation reasoning
    print(f"\n  Chain-of-Causation reasoning:")
    if extra and "cot" in extra and extra["cot"]:
        coc_text = extra["cot"][0]
        if isinstance(coc_text, list):
            coc_text = coc_text[0] if coc_text else "(empty)"
        print(f"  {coc_text}")
    else:
        print(f"  (no reasoning generated)")

    print(f"\n  Inference time: {t_infer:.2f}s")
    print(f"  Inference rate: {1.0/t_infer:.1f} Hz")

    # Verdict
    print()
    print("=" * 70)
    valid_traj = not np.isnan(pred_np).any() and not np.isinf(pred_np).any()
    if valid_traj:
        print("  ✅ FEASIBILITY TEST PASSED")
        print("  The model produces valid trajectories from single-camera indoor input.")
        print("  Ready to proceed with Phase 1: LoRA domain adaptation.")
    else:
        print("  ❌ FEASIBILITY TEST FAILED")
        print("  The model did not produce valid trajectories.")
        print("  Consider trying crop-shift or single-channel input adapter modes.")
    print("=" * 70)

    # Memory usage
    if torch.cuda.is_available():
        mem_used = torch.cuda.max_memory_allocated(device) / 1e9
        mem_total = torch.cuda.get_device_properties(args.gpu).total_memory / 1e9
        print(f"\n  GPU memory: {mem_used:.1f} / {mem_total:.1f} GB used")


if __name__ == "__main__":
    main()
