"""
Hierarchical Control System for AlpaLite Deployment

Combines:
  1. VLA Reasoning Module (3-5 Hz) — student model inference
  2. Reactive Controller (50 Hz) — fast MLP for immediate commands
  3. AEB Safety Layer (10 Hz) — RPLidar obstacle detection
  4. Watchdog Timer — emergency stop on VLA stall

This architecture provides real-time responsiveness (via the reactive controller)
while benefiting from VLA reasoning (at a lower frequency).
"""

import time
import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class ControlCommand:
    """A timestamped control command."""
    steering: float = 0.0
    throttle: float = 0.0
    timestamp: float = 0.0
    source: str = "none"  # 'vla', 'reactive', 'aeb', 'watchdog'
    emergency_stop: bool = False


class HierarchicalController:
    """Hierarchical control combining VLA reasoning with reactive control.

    Architecture:
        Camera → [VLA Module @ 3-5Hz] → trajectory_plan (shared state)
             ↘                            ↓
              → [Reactive Controller @ 50Hz] → motor commands
                         ↑
        IMU data ────────┘

        RPLidar → [AEB @ 10Hz] → emergency_stop override

    The reactive controller runs at high frequency, interpolating between
    VLA trajectory updates. If the VLA stalls, the watchdog triggers a stop.
    """

    def __init__(
        self,
        vla_hz=5.0,
        reactive_hz=50.0,
        aeb_hz=10.0,
        watchdog_timeout_s=0.5,
        aeb_distance_m=0.5,
    ):
        """
        Args:
            vla_hz: VLA inference frequency (depends on model + hardware)
            reactive_hz: Reactive controller loop frequency
            aeb_hz: AEB safety check frequency
            watchdog_timeout_s: Max allowed VLA inference delay before e-stop
            aeb_distance_m: Minimum safe distance for AEB
        """
        self.vla_hz = vla_hz
        self.reactive_hz = reactive_hz
        self.aeb_hz = aeb_hz
        self.watchdog_timeout_s = watchdog_timeout_s
        self.aeb_distance_m = aeb_distance_m

        # Shared state (thread-safe via locks)
        self._lock = threading.Lock()
        self._trajectory_plan = None
        self._last_vla_timestamp = 0.0
        self._emergency_stop = False
        self._imu_data = None
        self._running = False

        # Latest command output
        self._latest_command = ControlCommand()

    def update_vla_trajectory(self, trajectory_waypoints, timestamp=None):
        """Called by the VLA module when a new trajectory is available.

        Args:
            trajectory_waypoints: np.array (N, 3) in ego frame
            timestamp: When the VLA produced this result
        """
        with self._lock:
            self._trajectory_plan = trajectory_waypoints
            self._last_vla_timestamp = timestamp or time.time()

    def update_imu(self, linear_accel, angular_vel, heading):
        """Called by the IMU at high frequency.

        Args:
            linear_accel: np.array (3,) — [ax, ay, az] in m/s²
            angular_vel: np.array (3,) — [gx, gy, gz] in rad/s
            heading: float — yaw heading in radians
        """
        with self._lock:
            self._imu_data = {
                "linear_accel": linear_accel,
                "angular_vel": angular_vel,
                "heading": heading,
                "timestamp": time.time(),
            }

    def update_lidar(self, min_distance_forward):
        """Called by the LiDAR at its scan rate.

        Args:
            min_distance_forward: Minimum distance to any obstacle in the
                                  forward cone (meters)
        """
        with self._lock:
            if min_distance_forward < self.aeb_distance_m:
                self._emergency_stop = True
            else:
                self._emergency_stop = False

    def get_command(self):
        """Get the current control command (called at motor control frequency).

        Returns:
            ControlCommand with steering, throttle, and source info
        """
        with self._lock:
            now = time.time()

            # Priority 1: AEB emergency stop
            if self._emergency_stop:
                return ControlCommand(
                    steering=0.0,
                    throttle=0.0,
                    timestamp=now,
                    source="aeb",
                    emergency_stop=True,
                )

            # Priority 2: Watchdog — VLA hasn't updated in too long
            vla_age = now - self._last_vla_timestamp
            if self._last_vla_timestamp > 0 and vla_age > self.watchdog_timeout_s:
                return ControlCommand(
                    steering=0.0,
                    throttle=0.0,
                    timestamp=now,
                    source="watchdog",
                    emergency_stop=True,
                )

            # Priority 3: Reactive control (interpolate from VLA trajectory)
            if self._trajectory_plan is not None:
                cmd = self._reactive_step(self._trajectory_plan, vla_age)
                cmd.timestamp = now
                cmd.source = "reactive"
                self._latest_command = cmd
                return cmd

            # No trajectory yet — hold still
            return ControlCommand(
                steering=0.0,
                throttle=0.0,
                timestamp=now,
                source="none",
            )

    def _reactive_step(self, trajectory, age_seconds):
        """Fast reactive control step.

        Picks the appropriate waypoint from the trajectory based on how
        much time has elapsed since the VLA generated it, then computes
        an immediate steering command.

        Args:
            trajectory: np.array (N, 3) waypoints at 10Hz
            age_seconds: Time since the VLA generated this trajectory
        """
        # The trajectory is at 10Hz, so index = age * 10
        idx = int(age_seconds * 10.0)
        idx = min(idx, len(trajectory) - 2)

        # Use the next few waypoints for Pure Pursuit
        upcoming = trajectory[idx:]
        if len(upcoming) < 2:
            return ControlCommand(steering=0.0, throttle=0.0)

        # Simple Pure Pursuit on the upcoming segment
        target = upcoming[min(3, len(upcoming) - 1)]  # ~0.3s ahead
        x, y = target[0], target[1]
        dist = np.sqrt(x**2 + y**2)

        if dist < 1e-6:
            return ControlCommand(steering=0.0, throttle=0.3)

        # Pure pursuit curvature
        curvature = 2.0 * y / (dist**2)
        steering = float(np.clip(np.arctan(curvature * 0.3), -0.5, 0.5))

        # Speed based on curvature
        speed_factor = 1.0 / (1.0 + 2.0 * abs(curvature))
        throttle = float(np.clip(0.2 + 0.8 * speed_factor, 0.0, 1.0))

        # IMU correction: dampen if angular velocity is high (sliding)
        if self._imu_data is not None:
            gz = abs(self._imu_data["angular_vel"][2])
            if gz > 1.0:  # rad/s — significant rotation
                throttle *= 0.5  # Slow down

        return ControlCommand(steering=steering, throttle=throttle)
