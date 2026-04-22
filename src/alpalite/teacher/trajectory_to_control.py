"""
Trajectory-to-Control Converter

Alpamayo-R1 outputs 64 trajectory waypoints over a 6.4-second horizon at 10Hz,
each as (x, y, z) + R_rot in the ego frame.

This module converts those trajectory waypoints into immediate robot control
commands: (steering_angle, throttle).

Implements a Pure Pursuit path-tracking controller.
"""

import numpy as np


class TrajectoryToControl:
    """Converts Alpamayo trajectory predictions to steering/throttle commands."""

    def __init__(
        self,
        lookahead_distance=0.5,
        wheel_base=0.3,
        max_steering=0.5,
        max_speed=1.0,
        min_speed=0.1,
        speed_curvature_gain=0.5,
    ):
        """
        Args:
            lookahead_distance: Pure pursuit lookahead distance (meters)
            wheel_base: Distance between front and rear axles (meters)
            max_steering: Maximum steering angle in radians
            max_speed: Maximum forward speed in m/s
            min_speed: Minimum forward speed in m/s (to keep moving)
            speed_curvature_gain: How much to slow down for curves
        """
        self.lookahead_distance = lookahead_distance
        self.wheel_base = wheel_base
        self.max_steering = max_steering
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.speed_curvature_gain = speed_curvature_gain

    def convert(self, trajectory_waypoints):
        """Convert a trajectory to an immediate (steering, throttle) command.

        Uses Pure Pursuit: find the waypoint at the lookahead distance,
        compute the steering angle to reach it.

        Args:
            trajectory_waypoints: np.array of shape (N, 3) — (x, y, z) waypoints
                                  in the ego (robot) coordinate frame.
                                  x = forward, y = left, z = up.

        Returns:
            dict with:
                'steering': float, steering angle in radians (+ = left, - = right)
                'throttle': float, speed command in [0, 1] (fraction of max_speed)
                'target_point': np.array (2,), the selected lookahead point (x, y)
                'curvature': float, estimated path curvature at the lookahead point
        """
        if trajectory_waypoints is None or len(trajectory_waypoints) < 2:
            return {
                "steering": 0.0,
                "throttle": 0.0,
                "target_point": np.zeros(2),
                "curvature": 0.0,
            }

        # Extract 2D path (x, y) — ignore z for ground robots
        path_2d = trajectory_waypoints[:, :2]

        # Find the lookahead point
        target_point = self._find_lookahead_point(path_2d)

        # Compute steering via Pure Pursuit
        steering = self._pure_pursuit_steering(target_point)

        # Compute curvature for speed modulation
        curvature = self._estimate_curvature(path_2d)

        # Modulate speed based on curvature (slow down for curves)
        speed_factor = 1.0 / (1.0 + self.speed_curvature_gain * abs(curvature))
        speed = self.min_speed + (self.max_speed - self.min_speed) * speed_factor
        throttle = np.clip(speed / self.max_speed, 0.0, 1.0)

        return {
            "steering": float(np.clip(steering, -self.max_steering, self.max_steering)),
            "throttle": float(throttle),
            "target_point": target_point,
            "curvature": float(curvature),
        }

    def _find_lookahead_point(self, path_2d):
        """Find the point on the path at the lookahead distance.

        Walks along the path from the robot's position (origin) and
        interpolates to find the exact point at the lookahead distance.
        """
        # Compute cumulative distances along the path
        diffs = np.diff(path_2d, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        cumulative_dist = np.concatenate([[0.0], np.cumsum(segment_lengths)])

        # Find the segment containing the lookahead distance
        if cumulative_dist[-1] < self.lookahead_distance:
            # Path is shorter than lookahead — use the last point
            return path_2d[-1]

        # Interpolate
        idx = np.searchsorted(cumulative_dist, self.lookahead_distance) - 1
        idx = max(0, min(idx, len(path_2d) - 2))

        # Linear interpolation within the segment
        remaining = self.lookahead_distance - cumulative_dist[idx]
        if segment_lengths[idx] > 1e-6:
            alpha = remaining / segment_lengths[idx]
        else:
            alpha = 0.0

        target = path_2d[idx] + alpha * (path_2d[idx + 1] - path_2d[idx])
        return target

    def _pure_pursuit_steering(self, target_point):
        """Compute steering angle using Pure Pursuit geometry.

        The robot is at the origin facing forward (+x direction).
        target_point is (x, y) in the robot frame.
        """
        x, y = target_point
        distance = np.sqrt(x**2 + y**2)

        if distance < 1e-6:
            return 0.0

        # Pure pursuit: curvature = 2 * y / L^2
        curvature = 2.0 * y / (distance**2)

        # Steering angle from bicycle model: delta = atan(curvature * wheel_base)
        steering = np.arctan(curvature * self.wheel_base)

        return steering

    def _estimate_curvature(self, path_2d, num_points=10):
        """Estimate average curvature of the near-term path.

        Uses the first `num_points` waypoints to estimate how curved the path is.
        """
        pts = path_2d[:min(num_points, len(path_2d))]
        if len(pts) < 3:
            return 0.0

        # Estimate curvature using the Menger curvature formula
        curvatures = []
        for i in range(len(pts) - 2):
            p1, p2, p3 = pts[i], pts[i + 1], pts[i + 2]
            # Area of triangle
            area = 0.5 * abs(
                (p2[0] - p1[0]) * (p3[1] - p1[1])
                - (p3[0] - p1[0]) * (p2[1] - p1[1])
            )
            # Side lengths
            a = np.linalg.norm(p2 - p1)
            b = np.linalg.norm(p3 - p2)
            c = np.linalg.norm(p3 - p1)
            denom = a * b * c
            if denom > 1e-8:
                curvatures.append(4.0 * area / denom)

        return np.mean(curvatures) if curvatures else 0.0

    def get_trajectory_commands(self, trajectory_waypoints, num_steps=5):
        """Generate a sequence of control commands from the trajectory.

        Instead of just the immediate command, generates `num_steps` commands
        by stepping through the trajectory. Useful for action chunking.

        Args:
            trajectory_waypoints: np.array of shape (N, 3)
            num_steps: Number of future control steps to generate

        Returns:
            list of dicts, each with 'steering' and 'throttle'
        """
        commands = []
        step_size = max(1, len(trajectory_waypoints) // num_steps)

        for i in range(num_steps):
            start_idx = i * step_size
            remaining_path = trajectory_waypoints[start_idx:]
            if len(remaining_path) < 2:
                # Pad with the last command
                commands.append(commands[-1] if commands else {"steering": 0.0, "throttle": 0.0})
            else:
                cmd = self.convert(remaining_path)
                commands.append({"steering": cmd["steering"], "throttle": cmd["throttle"]})

        return commands
