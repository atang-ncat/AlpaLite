#!/usr/bin/env python3
"""
AlpaLite Data Collection — Dataset Extraction Script

Converts rosbag2 recordings into the synchronized 10Hz training format
expected by the Alpamayo domain adaptation pipeline.

Input:  data/rosbags/session_*   (rosbag2 directories)
Output: data/indoor_driving/     (JPEG images + JSONL actions)

Output structure:
    data/indoor_driving/
    ├── train/
    │   ├── images/          # JPEG frames at 10Hz
    │   │   ├── 000000.jpg
    │   │   ├── 000001.jpg
    │   │   └── ...
    │   ├── actions.jsonl    # {index, timestamp_ns, linear_x, angular_z}
    │   └── metadata.json    # Dataset info
    └── val/
        ├── images/
        ├── actions.jsonl
        └── metadata.json

Usage:
    python3 dataset-collection/scripts/extract_dataset.py \\
        --bag-dir dataset-collection/data/rosbags/ \\
        --output-dir dataset-collection/data/indoor_driving/ \\
        --sample-rate 10 \\
        --split-ratio 0.9
"""

import argparse
import json
import os
import sys
import glob
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np

try:
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
except ImportError:
    print("Error: 'rosbags' package not installed.")
    print("Install with: pip install rosbags")
    sys.exit(1)

try:
    import cv2
except ImportError:
    print("Error: 'opencv-python' package not installed.")
    print("Install with: pip install opencv-python")
    sys.exit(1)


@dataclass
class SyncedSample:
    """A single time-synchronized sample."""
    timestamp_ns: int
    image_data: bytes           # Compressed image bytes (JPEG/PNG from bag)
    linear_x: float             # cmd_vel linear.x
    angular_z: float            # cmd_vel angular.z
    joy_axes: List[float] = field(default_factory=list)
    joy_buttons: List[int] = field(default_factory=list)


def find_bag_dirs(bag_dir: str) -> List[Path]:
    """Find all rosbag2 session directories."""
    bag_path = Path(bag_dir)
    if not bag_path.exists():
        print(f"Error: Bag directory not found: {bag_dir}")
        sys.exit(1)

    # Look for directories that contain metadata.yaml (rosbag2 format)
    bags = []
    for entry in sorted(bag_path.iterdir()):
        if entry.is_dir():
            meta = entry / 'metadata.yaml'
            if meta.exists():
                bags.append(entry)

    if not bags:
        print(f"No rosbag2 directories found in {bag_dir}")
        print("Looking for directories containing 'metadata.yaml'")
        sys.exit(1)

    return bags


def extract_bag(bag_path: Path, sample_interval_ns: int,
                sync_tolerance_ns: int = 50_000_000) -> List[SyncedSample]:
    """
    Extract synchronized image+action samples from a single rosbag.

    Strategy:
    1. Read all cmd_vel messages and build a time-indexed array
    2. Iterate through camera images at the desired sample rate
    3. For each sampled image, find the nearest cmd_vel within tolerance
    """
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    samples = []

    # Topic names to look for (try multiple variants)
    # Prefer raw images (higher quality), fall back to compressed
    raw_image_topics = [
        '/camera/camera/color/image_raw',
        '/camera/color/image_raw',
        '/camera/image_raw',
    ]
    compressed_image_topics = [
        '/camera/camera/color/image_raw/compressed',
        '/camera/color/image_raw/compressed',
        '/camera/image_raw/compressed',
    ]
    cmd_vel_topic = '/cmd_vel'
    joy_topic = '/joy'
    camera_info_topics = [
        '/camera/camera/color/camera_info',
        '/camera/color/camera_info',
    ]

    print(f"  Opening bag: {bag_path.name}")

    with AnyReader([bag_path], default_typestore=typestore) as reader:
        # Identify available topics
        available_topics = {c.topic for c in reader.connections}
        print(f"    Available topics: {available_topics}")

        # Find the image topic — prefer raw, fall back to compressed
        image_topic = None
        using_raw = False
        for t in raw_image_topics:
            if t in available_topics:
                image_topic = t
                using_raw = True
                break
        if image_topic is None:
            for t in compressed_image_topics:
                if t in available_topics:
                    image_topic = t
                    using_raw = False
                    break

        if image_topic is None:
            print(f"    ⚠️  No image topic found, skipping this bag")
            return []

        if cmd_vel_topic not in available_topics:
            print(f"    ⚠️  No /cmd_vel topic found, skipping this bag")
            return []

        img_type = "raw" if using_raw else "compressed"
        print(f"    Using image topic: {image_topic} ({img_type})")

        # ── Pass 1: Read all cmd_vel messages ────────────────────
        print(f"    Reading cmd_vel messages...")
        cmd_vel_data = []  # List of (timestamp_ns, linear_x, angular_z)

        connections_cmd = [c for c in reader.connections if c.topic == cmd_vel_topic]
        for connection, timestamp, rawdata in reader.messages(connections=connections_cmd):
            msg = reader.deserialize(rawdata, connection.msgtype)
            cmd_vel_data.append((timestamp, msg.linear.x, msg.angular.z))

        print(f"    Found {len(cmd_vel_data)} cmd_vel messages")

        if len(cmd_vel_data) == 0:
            print(f"    ⚠️  No cmd_vel data, skipping this bag")
            return []

        # Convert to numpy for fast nearest-neighbor lookup
        cmd_times = np.array([d[0] for d in cmd_vel_data], dtype=np.int64)
        cmd_lin = np.array([d[1] for d in cmd_vel_data], dtype=np.float64)
        cmd_ang = np.array([d[2] for d in cmd_vel_data], dtype=np.float64)

        # ── Pass 2: Read all joy messages (optional) ─────────────
        joy_data = {}  # timestamp_ns -> (axes, buttons)
        joy_times = np.array([], dtype=np.int64)

        if joy_topic in available_topics:
            print(f"    Reading joy messages...")
            connections_joy = [c for c in reader.connections if c.topic == joy_topic]
            joy_list = []
            for connection, timestamp, rawdata in reader.messages(connections=connections_joy):
                msg = reader.deserialize(rawdata, connection.msgtype)
                joy_list.append((timestamp, list(msg.axes), list(msg.buttons)))

            if joy_list:
                joy_times = np.array([j[0] for j in joy_list], dtype=np.int64)
                joy_data = {j[0]: (j[1], j[2]) for j in joy_list}
                print(f"    Found {len(joy_list)} joy messages")

        # ── Pass 3: Sample images at target rate ─────────────────
        print(f"    Sampling images at {1e9 / sample_interval_ns:.0f} Hz...")

        connections_img = [c for c in reader.connections if c.topic == image_topic]
        last_sample_time = 0
        skipped = 0
        synced = 0

        for connection, timestamp, rawdata in reader.messages(connections=connections_img):
            # Subsample to target rate
            if timestamp - last_sample_time < sample_interval_ns:
                skipped += 1
                continue

            last_sample_time = timestamp

            # Find nearest cmd_vel
            idx = np.argmin(np.abs(cmd_times - timestamp))
            time_diff = abs(int(cmd_times[idx]) - int(timestamp))

            if time_diff > sync_tolerance_ns:
                skipped += 1
                continue

            # Deserialize image
            msg = reader.deserialize(rawdata, connection.msgtype)

            if using_raw:
                # Raw image: pixel data needs to be reshaped and JPEG-encoded
                try:
                    img = np.frombuffer(bytes(msg.data), dtype=np.uint8)
                    img = img.reshape((msg.height, msg.width, -1))
                    # Convert RGB to BGR for cv2
                    if img.shape[2] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    _, encoded = cv2.imencode('.jpg', img,
                                              [cv2.IMWRITE_JPEG_QUALITY, 95])
                    image_bytes = bytes(encoded)
                except Exception as e:
                    skipped += 1
                    continue
            else:
                # Compressed image: already JPEG/PNG encoded
                image_bytes = bytes(msg.data)

            # Find nearest joy (optional)
            joy_axes = []
            joy_buttons = []
            if len(joy_times) > 0:
                joy_idx = np.argmin(np.abs(joy_times - timestamp))
                joy_key = int(joy_times[joy_idx])
                if joy_key in joy_data:
                    joy_axes, joy_buttons = joy_data[joy_key]

            sample = SyncedSample(
                timestamp_ns=int(timestamp),
                image_data=image_bytes,
                linear_x=float(cmd_lin[idx]),
                angular_z=float(cmd_ang[idx]),
                joy_axes=joy_axes,
                joy_buttons=joy_buttons,
            )
            samples.append(sample)
            synced += 1

        print(f"    Extracted {synced} synchronized samples (skipped {skipped})")

    return samples


def save_split(samples: List[SyncedSample], output_dir: Path,
               split_name: str, start_index: int) -> int:
    """Save a set of samples to disk. Returns the number of samples saved."""
    split_dir = output_dir / split_name
    images_dir = split_dir / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)

    actions_path = split_dir / 'actions.jsonl'

    count = 0
    with open(actions_path, 'w') as f:
        for i, sample in enumerate(samples):
            global_idx = start_index + i
            img_filename = f'{global_idx:06d}.jpg'
            img_path = images_dir / img_filename

            # Decode compressed image and save as JPEG
            img_array = np.frombuffer(sample.image_data, dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

            if img is None:
                print(f"    ⚠️  Could not decode image {global_idx}, skipping")
                continue

            cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Write action record
            record = {
                'index': global_idx,
                'timestamp_ns': sample.timestamp_ns,
                'image': img_filename,
                'linear_x': round(float(sample.linear_x), 6),
                'angular_z': round(float(sample.angular_z), 6),
            }

            if sample.joy_axes:
                record['joy_axes'] = [round(float(a), 4) for a in sample.joy_axes]
            if sample.joy_buttons:
                record['joy_buttons'] = [int(b) for b in sample.joy_buttons]

            f.write(json.dumps(record) + '\n')
            count += 1

    return count


def main():
    parser = argparse.ArgumentParser(
        description='Extract synchronized training data from rosbag2 recordings')
    parser.add_argument('--bag-dir', required=True,
                        help='Directory containing rosbag2 session directories')
    parser.add_argument('--output-dir', required=True,
                        help='Output directory for extracted dataset')
    parser.add_argument('--sample-rate', type=int, default=10,
                        help='Target sample rate in Hz (default: 10)')
    parser.add_argument('--split-ratio', type=float, default=0.9,
                        help='Train/val split ratio (default: 0.9 = 90%% train)')
    parser.add_argument('--sync-tolerance-ms', type=int, default=50,
                        help='Max time difference for sync in ms (default: 50)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for train/val split')
    args = parser.parse_args()

    sample_interval_ns = int(1e9 / args.sample_rate)
    sync_tolerance_ns = args.sync_tolerance_ms * 1_000_000
    output_dir = Path(args.output_dir)

    print("╔══════════════════════════════════════════════════╗")
    print("║      AlpaLite Dataset Extraction                ║")
    print("╠══════════════════════════════════════════════════╣")
    print(f"║  Bag dir:      {args.bag_dir}")
    print(f"║  Output dir:   {args.output_dir}")
    print(f"║  Sample rate:  {args.sample_rate} Hz")
    print(f"║  Split ratio:  {args.split_ratio:.0%} train / {1 - args.split_ratio:.0%} val")
    print(f"║  Sync tol:     {args.sync_tolerance_ms} ms")
    print("╚══════════════════════════════════════════════════╝")
    print()

    # ── Find all bags ────────────────────────────────────────────
    bags = find_bag_dirs(args.bag_dir)
    print(f"Found {len(bags)} rosbag2 sessions:")
    for b in bags:
        print(f"  📦 {b.name}")
    print()

    # ── Extract samples from all bags ────────────────────────────
    all_samples = []
    for bag in bags:
        samples = extract_bag(bag, sample_interval_ns, sync_tolerance_ns)
        all_samples.extend(samples)
        print()

    print(f"Total extracted samples: {len(all_samples)}")

    if len(all_samples) == 0:
        print("No samples extracted. Check your bag recordings.")
        sys.exit(1)

    # ── Split (preserve temporal order) ────────────────────────────
    # DON'T shuffle — Alpamayo needs consecutive frames for its
    # temporal window (4 frames @ 10Hz) and egomotion history.
    # Split by taking the last N% of samples as validation.
    split_point = int(len(all_samples) * args.split_ratio)
    train_samples = all_samples[:split_point]
    val_samples = all_samples[split_point:]

    print(f"Train samples: {len(train_samples)} (first {args.split_ratio:.0%} temporally)")
    print(f"Val samples:   {len(val_samples)} (last {1 - args.split_ratio:.0%} temporally)")
    print()

    # ── Save to disk ─────────────────────────────────────────────
    print("Saving train split...")
    train_count = save_split(train_samples, output_dir, 'train', start_index=0)
    print(f"  Saved {train_count} train samples")

    print("Saving val split...")
    val_count = save_split(val_samples, output_dir, 'val',
                           start_index=len(train_samples))
    print(f"  Saved {val_count} val samples")

    # ── Save metadata ────────────────────────────────────────────
    for split_name, count, split_samples in [
        ('train', train_count, train_samples),
        ('val', val_count, val_samples)
    ]:
        metadata = {
            'project': 'AlpaLite',
            'description': 'Indoor driving dataset for VLA domain adaptation',
            'sample_rate_hz': args.sample_rate,
            'total_samples': count,
            'source_bags': [b.name for b in bags],
            'sync_tolerance_ms': args.sync_tolerance_ms,
            'split': split_name,
            'split_ratio': args.split_ratio,
            'action_space': {
                'linear_x': {
                    'description': 'Forward/reverse velocity (m/s)',
                    'range': [-0.5, 0.5],
                },
                'angular_z': {
                    'description': 'Steering angular velocity (rad/s)',
                    'range': [-1.0, 1.0],
                },
            },
            'image': {
                'format': 'JPEG',
                'quality': 95,
                'source_resolution': '1280x720',
            },
        }
        meta_path = output_dir / split_name / 'metadata.json'
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

    # ── Summary ──────────────────────────────────────────────────
    print()
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("  ✅ Dataset extraction complete!")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  📁 Output:  {output_dir}")
    print(f"  🏋️  Train:   {train_count} samples")
    print(f"  🧪 Val:     {val_count} samples")
    print(f"  📊 Total:   {train_count + val_count} samples")

    # Action statistics
    if all_samples:
        all_lin = [s.linear_x for s in all_samples]
        all_ang = [s.angular_z for s in all_samples]
        print(f"  📈 linear_x:  mean={np.mean(all_lin):.4f}, "
              f"std={np.std(all_lin):.4f}, "
              f"range=[{np.min(all_lin):.4f}, {np.max(all_lin):.4f}]")
        print(f"  📈 angular_z: mean={np.mean(all_ang):.4f}, "
              f"std={np.std(all_ang):.4f}, "
              f"range=[{np.min(all_ang):.4f}, {np.max(all_ang):.4f}]")

    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")


if __name__ == '__main__':
    main()
