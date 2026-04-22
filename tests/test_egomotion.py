"""Tests for the Egomotion Estimator module."""

import numpy as np
import pytest

from alpalite.data.egomotion import EgomotionEstimator


class TestEgomotionEstimator:
    """Test the egomotion estimator."""

    def setup_method(self):
        self.estimator = EgomotionEstimator(wheel_base=0.3, wheel_radius=0.05)

    def test_initial_state_is_origin(self):
        """Estimator should start at the origin."""
        history = self.estimator.get_egomotion_history()
        assert history["positions"].shape == (16, 3)
        assert history["rotations"].shape == (16, 3, 3)
        assert history["timestamps"].shape == (16,)
        np.testing.assert_array_equal(history["positions"], np.zeros((16, 3)))

    def test_straight_line_motion(self):
        """Moving straight should increase x position."""
        for i in range(20):
            t = i * 0.1  # 10Hz
            self.estimator.update(
                steering_angle=0.0,
                speed=1.0,
                timestamp=t,
            )

        history = self.estimator.get_egomotion_history()
        # In ego frame, the latest position is always at origin
        # Past positions should be behind (negative x)
        assert history["positions"][0, 0] < 0  # First waypoint is behind

    def test_turning_changes_heading(self):
        """Non-zero steering should change the heading."""
        self.estimator.update(steering_angle=0.0, speed=0.0, timestamp=0.0)

        for i in range(1, 20):
            t = i * 0.1
            self.estimator.update(
                steering_angle=0.3,
                speed=0.5,
                timestamp=t,
            )

        # Check that heading has changed (lateral displacement in ego frame)
        history = self.estimator.get_egomotion_history()
        # With turning, early waypoints should have non-zero y in ego frame
        assert not np.allclose(history["positions"][:, 1], 0.0, atol=0.01)

    def test_imu_heading_override(self):
        """IMU heading should override integrated heading."""
        self.estimator.update(steering_angle=0.0, speed=1.0, timestamp=0.0)
        self.estimator.update(
            steering_angle=0.0,
            speed=1.0,
            imu_heading=np.pi / 4,
            timestamp=0.5,
        )
        assert abs(self.estimator.heading - np.pi / 4) < 1e-6

    def test_reset(self):
        """Reset should clear all state."""
        self.estimator.update(steering_angle=0.1, speed=1.0, timestamp=0.0)
        self.estimator.update(steering_angle=0.1, speed=1.0, timestamp=0.5)
        self.estimator.reset()
        assert self.estimator.x == 0.0
        assert self.estimator.y == 0.0
        assert self.estimator.heading == 0.0
        assert len(self.estimator.history) == 0

    def test_history_length_capped(self):
        """History should never exceed HISTORY_LENGTH."""
        for i in range(100):
            self.estimator.update(
                steering_angle=0.0,
                speed=1.0,
                timestamp=i * 0.1,
            )
        assert len(self.estimator.history) <= EgomotionEstimator.HISTORY_LENGTH

    def test_ego_frame_latest_is_identity(self):
        """In ego frame, the latest rotation should be identity."""
        for i in range(20):
            self.estimator.update(
                steering_angle=0.1,
                speed=0.5,
                timestamp=i * 0.1,
            )

        history = self.estimator.get_egomotion_history()
        # Last rotation should be identity (we're rotating to ego frame)
        np.testing.assert_allclose(
            history["rotations"][-1], np.eye(3), atol=1e-10
        )
