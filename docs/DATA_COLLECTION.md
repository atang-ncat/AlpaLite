# Data Collection Protocol — AlpaLite

## Overview

Record **10,000+ image-action pairs** of manual driving on the Quanser Studio map
using the Dragonrise gamepad. The model needs to learn lane-following, curve
handling, and recovery from boundary drift — all from watching you drive.

---

## Equipment

| Item | Details |
|------|---------|
| **Controller** | Dragonrise gamepad (analog sticks) |
| **Camera** | Forward-facing RGB on robot |
| **Robot** | QCar (or your indoor platform) |
| **Map** | Quanser Studio — outer loop, inner loop, straight loop |
| **Software** | ROS 2, rosbag2 for recording |

---

## What the Model Needs to Learn

The teacher model (Alpamayo) will learn from your driving. Think of yourself as
the expert driver — the model will imitate exactly what you do. So:

✅ **Smooth, centered driving** — stay in the middle of your lane
✅ **Recovery maneuvers** — correct when you drift toward a boundary
✅ **Curve handling** — slow down for curves, speed up on straights
✅ **All three loops** — the model needs to see variety

❌ **No traffic rules for now** — ignore the traffic lights in Phase 1

> **Why no traffic lights?** The goal of Phase 1 is pure lane-following and
> trajectory prediction. Traffic light compliance is a separate capability
> that adds significant complexity (the model needs to detect lights, interpret
> state, AND decide to stop/go). We can add this as a Phase 1.5 extension
> once basic lane-following works. Keep the traffic lights **OFF** during
> recording to avoid confusing the model.

---

## Recording Setup

### rosbag2 Recording Command

```bash
# Create a new session directory first
mkdir -p data/rosbags

# Record with compression (adjust topic names to your robot)
ros2 bag record \
  /camera/image_raw/compressed \
  /cmd_vel \
  /imu/data \
  /odom \
  /joy \
  --output data/rosbags/session_$(date +%Y%m%d_%H%M%S) \
  --compression-mode message \
  --compression-format zstd
```

> **Tip:** Run this in a separate terminal and leave it running for the entire
> session. Start the bag recording BEFORE you start driving.

### Gamepad Mapping (Dragonrise)

Use the analog sticks for proportional control:

```
Left Stick Vertical  →  Throttle (forward/reverse)
Right Stick Horizontal → Steering (left/right)
```

Or if your ROS joy_node maps differently, verify with:
```bash
ros2 topic echo /joy
```

**Key:** Drive smoothly with the analog sticks. No sudden jerks. Pretend
you're driving a real car — smooth acceleration, gradual turns.

---

## Driving Sessions — What to Record

You need **5 types of driving data**. Each session is ~10-15 minutes of
continuous driving. Aim for **10-12 sessions total** across multiple days.

### Session Type 1: Normal Laps — Outer Loop (×3 sessions)

```
Goal:       Smooth, centered lane-following on the outer loop
Speed:      Moderate (~0.3-0.5 m/s)
Laps:       10-15 laps per session
Direction:  Both clockwise AND counter-clockwise
Focus:      Stay centered between the yellow center line and white boundary
```

**How to drive:**
1. Start anywhere on the outer loop
2. Drive at a comfortable, consistent speed
3. Keep the robot centered in its lane
4. Complete 5-7 laps clockwise, then 5-7 laps counter-clockwise
5. Vary your speed slightly — sometimes a bit faster, sometimes slower

### Session Type 2: Normal Laps — Inner Loop (×3 sessions)

```
Goal:       Same as above but on the tighter inner loop
Speed:      Slower (~0.2-0.4 m/s) — tighter curves need slower speed
Laps:       10-15 laps per session
Direction:  Both clockwise AND counter-clockwise
Focus:      Handling the tighter curve radii smoothly
```

### Session Type 3: Straight Loop Runs (×1 session)

```
Goal:       Straight-line driving and end-of-straight turns
Speed:      Moderate to fast (~0.3-0.6 m/s)
Runs:       15-20 back-and-forth runs
Focus:      Maintaining straight trajectory + smooth U-turns at ends
```

### Session Type 4: Recovery Maneuvers (×3 sessions) ⚠️ CRITICAL

```
Goal:       Teach the model what to do when it drifts toward boundaries
Speed:      Slow (~0.2-0.3 m/s)
Reps:       50+ recovery maneuvers per session
Location:   All three loops
Focus:      Deliberately drifting, then smoothly correcting
```

> **This is the most important data you'll collect.** Without recovery data,
> the model will only know how to drive perfectly centered — and the moment
> it drifts slightly, it won't know how to correct.

**How to record recovery maneuvers:**

1. Drive normally for a few seconds
2. **Deliberately** steer toward the right boundary (white/grey line)
3. When you're close to the line (~5-10 cm), **smoothly** steer back to center
4. Drive normally for a few seconds
5. **Deliberately** steer toward the left boundary (yellow center line)
6. **Smoothly** steer back to center
7. Repeat

**Vary the recoveries:**
- Shallow drifts (small angle, gradual correction)
- Medium drifts (moderate angle, firm correction)
- Aggressive drifts (close to the line, sharp but smooth correction)
- Recovery from the LEFT side and RIGHT side equally
- On straight sections AND on curves

### Session Type 5: Mixed Driving (×2 sessions)

```
Goal:       Natural driving across all loops, transitions included
Speed:      Variable
Duration:   15 minutes continuous driving
Location:   All loops, including transitions between loops
Focus:      Realistic driving that covers loop changes and varied conditions
```

**How to drive:**
1. Start on the outer loop
2. Drive a few laps, then transition to the inner loop
3. Drive a few laps, then transition to the straight loop
4. Loop back to the outer loop
5. Mix in some recovery maneuvers naturally
6. Vary your speed throughout

---

## Session Checklist

Use this checklist for each recording session:

```
Before Recording:
  □ Traffic lights are OFF
  □ Track is clear of obstacles
  □ Camera is clean and properly mounted
  □ Gamepad connected and tested (ros2 topic echo /joy)
  □ rosbag2 recording started
  □ Test drive — verify steering/throttle are responsive

During Recording:
  □ Drive smoothly (no sudden jerks on the analog sticks)
  □ Vary speed within the target range
  □ Cover clockwise AND counter-clockwise for loop sessions
  □ Include recovery maneuvers (especially in Type 4 sessions)
  □ If you crash or get stuck, stop, reposition, and continue

After Recording:
  □ Stop the rosbag recording (Ctrl+C)
  □ Note down session type, approximate lap count, any issues
  □ Verify bag file: ros2 bag info data/rosbags/session_XXXX
  □ Check bag size (should be ~500MB-2GB per 10-min session)
```

---

## Sample Count Estimates

| Session Type | Sessions | Est. Samples @ 10Hz | % of Total |
|-------------|----------|---------------------|------------|
| Outer Loop | 3 | ~2,700 (9 min × 10Hz × 3) | 25% |
| Inner Loop | 3 | ~2,700 | 25% |
| Straight Loop | 1 | ~900 | 8% |
| Recovery Maneuvers | 3 | ~2,700 | 25% |
| Mixed Driving | 2 | ~1,800 | 17% |
| **Total** | **12** | **~10,800** | **100%** |

This exceeds the 10,000 minimum target with some margin for dropped frames
and quality filtering.

---

## Lighting Conditions

If possible, record some sessions under different lighting:

- **Normal** (overhead lights on, no direct sunlight) — most sessions
- **Dim** (some lights off) — 1-2 sessions
- **Bright** (if there's window glare at certain times of day) — 1 session

This teaches the model to handle lighting variation. If you can't easily
change lighting, don't worry — it's a nice-to-have, not essential.

---

## Quality Verification

After all sessions are recorded, run a quick sanity check:

```bash
# Check all bags
for bag in data/rosbags/session_*/; do
  echo "=== $bag ==="
  ros2 bag info "$bag"
  echo
done
```

Look for:
- **Duration**: Each session should be 10-15 minutes
- **Message count**: Camera topic should have ~18,000-27,000 messages (30Hz × 10-15 min)
- **Topics**: All 5 topics present (`/camera`, `/cmd_vel`, `/imu`, `/odom`, `/joy`)

---

## Post-Recording: Extract Dataset

After all sessions are recorded, run the extraction script to convert
rosbags into the 10Hz synchronized training format:

```bash
python scripts/extract_dataset.py \
  --bag-dir data/rosbags/ \
  --output-dir data/indoor_driving/ \
  --sample-rate 10 \
  --split-ratio 0.9  # 90% train, 10% val
```

This produces the final training dataset used in Phase 1.

---

## Summary: Recording Schedule

| Day | Sessions | Type | Loop | Duration |
|-----|----------|------|------|----------|
| Day 1 | 1-2 | Normal Laps | Outer (CW + CCW) | ~25 min |
| Day 1 | 3 | Normal Laps | Inner (CW + CCW) | ~12 min |
| Day 2 | 4-5 | Normal Laps | Inner + Outer | ~25 min |
| Day 2 | 6 | Straight Loop | Straight | ~12 min |
| Day 3 | 7-9 | Recovery | All loops | ~35 min |
| Day 4 | 10-11 | Mixed Driving | All loops | ~25 min |
| Day 4 | 12 | Recovery (extra) | Focus on weak areas | ~12 min |

**Total recording time: ~2.5 hours across 4 days**

> **Tip:** Spreading across multiple days helps capture subtle lighting and
> environmental variations. Don't try to do it all in one marathon session.
