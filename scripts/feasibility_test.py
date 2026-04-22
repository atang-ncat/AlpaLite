"""Phase 0: Single-Camera Feasibility Test for Alpamayo-R1.

This script tests whether Alpamayo-R1 can produce valid trajectories
when fed single-camera input through the InputAdapter.

Usage:
    python scripts/feasibility_test.py --camera-mode replicate
    python scripts/feasibility_test.py --camera-mode crop_shift
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="AlpaLite: Single-Camera Feasibility Test")
    parser.add_argument(
        "--camera-mode",
        type=str,
        default="replicate",
        choices=["replicate", "crop_shift", "single_channel"],
        help="Input adapter strategy for single camera",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/Alpamayo-R1-10B",
        help="HuggingFace model ID",
    )
    parser.add_argument(
        "--test-image",
        type=str,
        default=None,
        help="Path to a test image from your indoor lab (optional)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("AlpaLite Feasibility Test")
    print("=" * 60)
    print(f"Model:        {args.model}")
    print(f"Camera Mode:  {args.camera_mode}")
    print(f"Test Image:   {args.test_image or '(synthetic)'}")
    print()

    # Step 1: Test InputAdapter
    print("[1/4] Testing InputAdapter...")
    try:
        from alpalite.teacher.input_adapter import InputAdapter
        import numpy as np

        adapter = InputAdapter(mode=args.camera_mode)

        if args.test_image:
            import cv2
            image = cv2.imread(args.test_image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # Generate a synthetic test image
            image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            print("  Using synthetic test image (provide --test-image for real test)")

        multi_cam = adapter.adapt(image)
        print(f"  ✓ Produced {len(multi_cam)} camera views")
        for name, frames in multi_cam.items():
            print(f"    {name}: {len(frames)} frames, shape {frames[0].shape}")
    except Exception as e:
        print(f"  ✗ InputAdapter failed: {e}")
        sys.exit(1)

    # Step 2: Test Egomotion
    print("\n[2/4] Testing EgomotionEstimator...")
    try:
        from alpalite.data.egomotion import EgomotionEstimator

        ego = EgomotionEstimator()
        for i in range(20):
            ego.update(steering_angle=0.0, speed=0.5, timestamp=i * 0.1)
        history = ego.get_egomotion_history()
        print(f"  ✓ Egomotion history: positions {history['positions'].shape}, "
              f"rotations {history['rotations'].shape}")
    except Exception as e:
        print(f"  ✗ EgomotionEstimator failed: {e}")
        sys.exit(1)

    # Step 3: Test TrajectoryToControl
    print("\n[3/4] Testing TrajectoryToControl...")
    try:
        from alpalite.teacher.trajectory_to_control import TrajectoryToControl
        import numpy as np

        controller = TrajectoryToControl()
        test_trajectory = np.array([[i * 0.1, 0.01 * i, 0.0] for i in range(64)])
        cmd = controller.convert(test_trajectory)
        print(f"  ✓ Control output: steering={cmd['steering']:.4f}, "
              f"throttle={cmd['throttle']:.4f}")
    except Exception as e:
        print(f"  ✗ TrajectoryToControl failed: {e}")
        sys.exit(1)

    # Step 4: Check model availability (don't load yet)
    print("\n[4/4] Checking model availability...")
    try:
        from huggingface_hub import model_info
        info = model_info(args.model)
        print(f"  ✓ Model found: {info.modelId}")
        print(f"    Tags: {', '.join(info.tags[:5])}")
    except Exception as e:
        print(f"  ⚠ Could not verify model (may need auth): {e}")
        print("    Run: huggingface-cli login")

    print("\n" + "=" * 60)
    print("Feasibility test complete!")
    print("Next step: Load the full model and run inference with your test image.")
    print("=" * 60)


if __name__ == "__main__":
    main()
