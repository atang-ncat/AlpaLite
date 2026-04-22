# Data Collection Protocol

## Overview

Collect 10,000+ image-action pairs from manual driving sessions in the indoor lab.
At least 40% should be "recovery" maneuvers.

## Equipment Setup

- Forward-facing RGB camera (minimum 640x480, ideally 1280x720+)
- Robot with wheel encoders (for odometry)
- IMU sensor (for heading estimation)
- Manual control interface (gamepad or keyboard)

## Recording Sessions

### Normal Driving (60%)
- Drive the robot along the designated lane path
- Maintain consistent speed (~0.3-0.5 m/s)
- Cover all sections of the track multiple times
- Vary lighting conditions (overhead lights on/off, window glare)

### Recovery Maneuvers (40%)
- Deliberately steer toward lane boundaries
- Record the corrective maneuver back to center
- Include recoveries from both left and right boundaries
- Include varying approach angles (shallow and steep)

## Data Format

Each sample in the dataset:
```json
{
  "timestamp": 1234567890.123,
  "image_path": "data/images/00001.jpg",
  "steering": 0.15,
  "throttle": 0.4,
  "egomotion": {
    "positions": [[x, y, z], ...],  // 16 waypoints
    "rotations": [[[r00, r01, r02], ...], ...],  // 16 rotation matrices
    "timestamps": [t0, t1, ...]  // 16 timestamps
  },
  "metadata": {
    "session_id": "session_001",
    "is_recovery": false,
    "track_section": "straight_1"
  }
}
```

## Recording at 10Hz

The data collection script synchronizes all sensors at 10Hz:
1. Capture camera frame
2. Read steering/throttle from controller
3. Compute egomotion from encoders + IMU
4. Save as a timestamped sample

## Quality Checks

After each session:
- Verify image-action synchronization
- Check for dropped frames (should be <1%)
- Visualize steering/throttle traces for consistency
- Flag any obvious sensor failures
