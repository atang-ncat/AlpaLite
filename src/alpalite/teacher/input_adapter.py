"""
Input Adapter: Single Camera → Multi-Camera Format for Alpamayo-R1

Alpamayo-R1 expects 4 synchronized camera views:
  - front-wide, front-tele, cross-left, cross-right
  - Each at 320x576 resolution after internal downsampling
  - With 4-frame temporal history at 10Hz

This module adapts a single forward-facing camera to fill these slots.
Three strategies are available:
  1. Replicate: Duplicate the single image across all 4 slots
  2. CropShift: Simulate multi-view via perspective crops of a wide-angle image
  3. SingleChannel: Modify model to accept 1 camera (requires architecture changes)
"""

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import torch
except ImportError:
    torch = None


class InputAdapter:
    """Adapts single-camera input to Alpamayo's multi-camera format."""

    # Alpamayo's expected input resolution (after internal downsampling)
    TARGET_H = 320
    TARGET_W = 576

    # Number of cameras Alpamayo expects
    NUM_CAMERAS = 4
    CAMERA_NAMES = ["front_wide", "front_tele", "cross_left", "cross_right"]

    # Number of temporal frames per camera
    TEMPORAL_FRAMES = 4  # 0.4s at 10Hz

    def __init__(self, mode="replicate", crop_params=None):
        """
        Args:
            mode: One of 'replicate', 'crop_shift', 'single_channel'
            crop_params: Optional dict with crop-and-shift parameters
        """
        if mode not in ("replicate", "crop_shift", "single_channel"):
            raise ValueError(f"Unknown mode: {mode}. Use 'replicate', 'crop_shift', or 'single_channel'")
        self.mode = mode
        self.crop_params = crop_params or self._default_crop_params()

    def _default_crop_params(self):
        """Default crop regions for simulating multi-view from a wide-angle image.

        These assume the input image is wider than TARGET_W (e.g., from a wide-angle lens).
        Each crop simulates a different camera perspective:
          - front_wide: center crop, full width
          - front_tele: center crop, zoomed in (narrower FOV)
          - cross_left: left-shifted crop
          - cross_right: right-shifted crop
        """
        return {
            "front_wide": {"x_offset": 0.0, "y_offset": 0.0, "scale": 1.0},
            "front_tele": {"x_offset": 0.0, "y_offset": 0.0, "scale": 0.6},
            "cross_left": {"x_offset": -0.3, "y_offset": 0.0, "scale": 0.8},
            "cross_right": {"x_offset": 0.3, "y_offset": 0.0, "scale": 0.8},
        }

    def adapt(self, image, temporal_buffer=None):
        """Convert a single camera image to multi-camera format.

        Args:
            image: numpy array (H, W, 3) RGB image from the single camera
            temporal_buffer: Optional list of previous frames for temporal context.
                           Should contain up to TEMPORAL_FRAMES-1 previous frames.

        Returns:
            dict with keys for each camera name, each containing a list of
            TEMPORAL_FRAMES images at TARGET_H x TARGET_W resolution.
        """
        if self.mode == "replicate":
            return self._replicate(image, temporal_buffer)
        elif self.mode == "crop_shift":
            return self._crop_shift(image, temporal_buffer)
        elif self.mode == "single_channel":
            return self._single_channel(image, temporal_buffer)

    def _resize(self, image):
        """Resize image to Alpamayo's expected resolution."""
        if cv2 is None:
            raise ImportError("opencv-python is required for image resizing")
        return cv2.resize(image, (self.TARGET_W, self.TARGET_H), interpolation=cv2.INTER_LINEAR)

    def _replicate(self, image, temporal_buffer=None):
        """Strategy 1: Replicate single image across all camera slots.

        Simplest approach — relies on LoRA to learn that all views are identical.
        """
        resized = self._resize(image)

        # Build temporal sequence
        frames = self._build_temporal_sequence(resized, temporal_buffer)

        # Replicate across all cameras
        return {name: frames.copy() for name in self.CAMERA_NAMES}

    def _crop_shift(self, image, temporal_buffer=None):
        """Strategy 2: Simulate multi-view via perspective crops.

        Crops different regions of the input image to simulate different camera
        viewpoints. Works best with wide-angle lenses (>120° FOV).
        """
        h, w = image.shape[:2]
        result = {}

        for cam_name in self.CAMERA_NAMES:
            params = self.crop_params[cam_name]
            cropped = self._apply_crop(image, h, w, params)
            resized = self._resize(cropped)
            frames = self._build_temporal_sequence(resized, temporal_buffer, cam_name)
            result[cam_name] = frames

        return result

    def _apply_crop(self, image, h, w, params):
        """Apply crop-and-shift to simulate a camera perspective."""
        scale = params["scale"]
        x_off = params["x_offset"]
        y_off = params["y_offset"]

        # Compute crop region
        crop_h = int(h * scale)
        crop_w = int(w * scale)

        # Center with offset
        cx = w // 2 + int(x_off * w)
        cy = h // 2 + int(y_off * h)

        x1 = max(0, cx - crop_w // 2)
        y1 = max(0, cy - crop_h // 2)
        x2 = min(w, x1 + crop_w)
        y2 = min(h, y1 + crop_h)

        return image[y1:y2, x1:x2]

    def _single_channel(self, image, temporal_buffer=None):
        """Strategy 3: Single channel mode — return only front_wide.

        This requires architectural modifications to Alpamayo's vision encoder
        to accept 1 camera instead of 4. Use only if the other strategies fail.
        """
        resized = self._resize(image)
        frames = self._build_temporal_sequence(resized, temporal_buffer)
        return {"front_wide": frames}

    def _build_temporal_sequence(self, current_frame, temporal_buffer=None, cam_name=None):
        """Build a temporal sequence of frames.

        Args:
            current_frame: The current frame (H, W, 3)
            temporal_buffer: Dict or list of previous frames
            cam_name: Camera name (for per-camera temporal buffers)

        Returns:
            List of TEMPORAL_FRAMES frames, oldest first.
        """
        if temporal_buffer is None:
            # No history available — replicate current frame
            return [current_frame.copy() for _ in range(self.TEMPORAL_FRAMES)]

        if isinstance(temporal_buffer, dict) and cam_name:
            prev_frames = temporal_buffer.get(cam_name, [])
        elif isinstance(temporal_buffer, list):
            prev_frames = temporal_buffer
        else:
            prev_frames = []

        # Pad with current frame if not enough history
        frames = list(prev_frames[-(self.TEMPORAL_FRAMES - 1):])
        while len(frames) < self.TEMPORAL_FRAMES - 1:
            frames.insert(0, current_frame.copy())
        frames.append(current_frame)

        return frames

    def to_tensor(self, multi_cam_dict):
        """Convert multi-camera dict to tensor format for model input.

        Args:
            multi_cam_dict: Output from adapt(), dict of camera_name -> list of frames

        Returns:
            torch.Tensor of shape (num_cameras, temporal_frames, 3, H, W) normalized to [0, 1]
        """
        if torch is None:
            raise ImportError("PyTorch is required for tensor conversion")

        tensors = []
        for cam_name in self.CAMERA_NAMES:
            if cam_name not in multi_cam_dict:
                continue
            frames = multi_cam_dict[cam_name]
            # Stack frames: (T, H, W, 3) -> (T, 3, H, W)
            cam_tensor = torch.stack([
                torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
                for f in frames
            ])
            tensors.append(cam_tensor)

        # (num_cameras, T, 3, H, W)
        return torch.stack(tensors)
