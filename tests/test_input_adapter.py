"""Tests for the Input Adapter module."""

import numpy as np
import pytest

from alpalite.teacher.input_adapter import InputAdapter


class TestInputAdapterReplicate:
    """Test the replicate mode of the input adapter."""

    def setup_method(self):
        self.adapter = InputAdapter(mode="replicate")

    def test_output_has_all_cameras(self):
        """Replicate mode should produce entries for all 4 cameras."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = self.adapter.adapt(image)
        assert set(result.keys()) == set(InputAdapter.CAMERA_NAMES)

    def test_temporal_frames_count(self):
        """Each camera should have TEMPORAL_FRAMES frames."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = self.adapter.adapt(image)
        for cam_name, frames in result.items():
            assert len(frames) == InputAdapter.TEMPORAL_FRAMES, (
                f"{cam_name} has {len(frames)} frames, expected {InputAdapter.TEMPORAL_FRAMES}"
            )

    def test_output_resolution(self):
        """All frames should be resized to TARGET_H x TARGET_W."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = self.adapter.adapt(image)
        for cam_name, frames in result.items():
            for frame in frames:
                assert frame.shape == (InputAdapter.TARGET_H, InputAdapter.TARGET_W, 3), (
                    f"{cam_name} frame shape {frame.shape}, expected "
                    f"({InputAdapter.TARGET_H}, {InputAdapter.TARGET_W}, 3)"
                )

    def test_all_cameras_identical(self):
        """In replicate mode, all camera images should be identical."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = self.adapter.adapt(image)
        reference = result[InputAdapter.CAMERA_NAMES[0]][0]
        for cam_name in InputAdapter.CAMERA_NAMES[1:]:
            np.testing.assert_array_equal(result[cam_name][0], reference)


class TestInputAdapterCropShift:
    """Test the crop-and-shift mode of the input adapter."""

    def setup_method(self):
        self.adapter = InputAdapter(mode="crop_shift")

    def test_output_has_all_cameras(self):
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = self.adapter.adapt(image)
        assert set(result.keys()) == set(InputAdapter.CAMERA_NAMES)

    def test_cameras_are_different(self):
        """Crop-shift should produce different views for each camera."""
        # Use a gradient image so crops are distinguishable
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        for i in range(640):
            image[:, i, :] = int(255 * i / 640)

        result = self.adapter.adapt(image)
        front_wide = result["front_wide"][0]
        cross_left = result["cross_left"][0]
        # These should not be identical (different crops)
        assert not np.array_equal(front_wide, cross_left)


class TestInputAdapterSingleChannel:
    """Test the single-channel mode of the input adapter."""

    def setup_method(self):
        self.adapter = InputAdapter(mode="single_channel")

    def test_only_front_wide(self):
        """Single channel mode should only return front_wide."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = self.adapter.adapt(image)
        assert "front_wide" in result
        assert len(result) == 1


class TestInputAdapterInvalid:
    """Test error handling."""

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            InputAdapter(mode="invalid")
