"""Tests for the Trajectory-to-Control converter."""

import numpy as np
import pytest

from alpalite.teacher.trajectory_to_control import TrajectoryToControl


class TestTrajectoryToControl:
    """Test the Pure Pursuit trajectory tracking controller."""

    def setup_method(self):
        self.controller = TrajectoryToControl(
            lookahead_distance=0.5,
            wheel_base=0.3,
            max_steering=0.5,
            max_speed=1.0,
        )

    def test_straight_trajectory_zero_steering(self):
        """A straight-line trajectory should yield ~zero steering."""
        # Straight line along x-axis
        waypoints = np.array([[i * 0.1, 0.0, 0.0] for i in range(64)])
        result = self.controller.convert(waypoints)
        assert abs(result["steering"]) < 0.05  # Near zero

    def test_left_curve_positive_steering(self):
        """A left curve should yield positive steering."""
        # Curve to the left (positive y)
        angles = np.linspace(0, np.pi / 4, 64)
        radius = 2.0
        waypoints = np.array([
            [radius * np.sin(a), radius * (1 - np.cos(a)), 0.0]
            for a in angles
        ])
        result = self.controller.convert(waypoints)
        assert result["steering"] > 0.0

    def test_right_curve_negative_steering(self):
        """A right curve should yield negative steering."""
        # Curve to the right (negative y)
        angles = np.linspace(0, np.pi / 4, 64)
        radius = 2.0
        waypoints = np.array([
            [radius * np.sin(a), -radius * (1 - np.cos(a)), 0.0]
            for a in angles
        ])
        result = self.controller.convert(waypoints)
        assert result["steering"] < 0.0

    def test_none_trajectory_returns_zero(self):
        """None trajectory should return zero commands."""
        result = self.controller.convert(None)
        assert result["steering"] == 0.0
        assert result["throttle"] == 0.0

    def test_short_trajectory_returns_zero(self):
        """Single-point trajectory should return zero commands."""
        result = self.controller.convert(np.array([[0.0, 0.0, 0.0]]))
        assert result["steering"] == 0.0
        assert result["throttle"] == 0.0

    def test_steering_clamped(self):
        """Steering should be clamped to max_steering."""
        # Very sharp curve
        waypoints = np.array([
            [0.1, 0.5, 0.0],
            [0.2, 1.5, 0.0],
        ])
        result = self.controller.convert(waypoints)
        assert abs(result["steering"]) <= self.controller.max_steering

    def test_throttle_in_range(self):
        """Throttle should always be in [0, 1]."""
        waypoints = np.array([[i * 0.1, 0.0, 0.0] for i in range(64)])
        result = self.controller.convert(waypoints)
        assert 0.0 <= result["throttle"] <= 1.0

    def test_slower_on_curves(self):
        """Throttle should be lower on curves than straight lines."""
        straight = np.array([[i * 0.1, 0.0, 0.0] for i in range(64)])
        curved = np.array([
            [2.0 * np.sin(a), 2.0 * (1 - np.cos(a)), 0.0]
            for a in np.linspace(0, np.pi / 2, 64)
        ])
        r_straight = self.controller.convert(straight)
        r_curved = self.controller.convert(curved)
        assert r_curved["throttle"] < r_straight["throttle"]

    def test_get_trajectory_commands_length(self):
        """get_trajectory_commands should return the requested number of steps."""
        waypoints = np.array([[i * 0.1, 0.0, 0.0] for i in range(64)])
        commands = self.controller.get_trajectory_commands(waypoints, num_steps=5)
        assert len(commands) == 5
