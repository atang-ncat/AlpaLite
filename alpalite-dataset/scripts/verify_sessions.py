#!/usr/bin/env python3
"""
AlpaLite Data Collection — Session Verification Script

Scans all recorded rosbag2 sessions and checks quality:
  - Duration (should be 10-15 minutes)
  - Required topics present
  - Message counts per topic
  - Estimated sample yield at 10Hz
  - Flags potential issues

Usage:
    python3 dataset-collection/scripts/verify_sessions.py \\
        --bag-dir dataset-collection/data/rosbags/
"""

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Optional

try:
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
except ImportError:
    print("Error: 'rosbags' package not installed.")
    print("Install with: pip install rosbags")
    sys.exit(1)


# ── Required and optional topics ─────────────────────────────────
REQUIRED_TOPICS = {
    'image': [
        '/camera/camera/color/image_raw/compressed',
        '/camera/color/image_raw/compressed',
        '/camera/image_raw/compressed',
    ],
    'cmd_vel': ['/cmd_vel'],
}

OPTIONAL_TOPICS = {
    'joy': ['/joy'],
    'imu': ['/camera/camera/imu', '/imu/data'],
    'odom': ['/odom'],
}

# Quality thresholds
MIN_DURATION_SEC = 120       # Minimum 2 minutes (warn below)
IDEAL_MIN_SEC = 600          # Ideal minimum 10 minutes
IDEAL_MAX_SEC = 1200         # Ideal maximum 20 minutes
MIN_IMAGE_COUNT = 600        # At least 600 images (~20s @ 30fps)


def find_topic(available: set, candidates: list) -> Optional[str]:
    """Find the first matching topic from candidates."""
    for t in candidates:
        if t in available:
            return t
    return None


def analyze_bag(bag_path: Path) -> Dict:
    """Analyze a single rosbag2 directory."""
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    result = {
        'name': bag_path.name,
        'path': str(bag_path),
        'valid': True,
        'warnings': [],
        'errors': [],
        'topics': {},
        'duration_sec': 0.0,
        'est_samples_10hz': 0,
    }

    try:
        with AnyReader([bag_path], default_typestore=typestore) as reader:
            available = {c.topic for c in reader.connections}

            # Check required topics
            for name, candidates in REQUIRED_TOPICS.items():
                found = find_topic(available, candidates)
                if found:
                    # Count messages for this topic
                    connections = [c for c in reader.connections if c.topic == found]
                    msg_count = sum(c.msgcount for c in connections)
                    result['topics'][name] = {
                        'topic': found,
                        'count': msg_count,
                    }
                else:
                    result['valid'] = False
                    result['errors'].append(f"Missing required topic: {name} (looked for {candidates})")

            # Check optional topics
            for name, candidates in OPTIONAL_TOPICS.items():
                found = find_topic(available, candidates)
                if found:
                    connections = [c for c in reader.connections if c.topic == found]
                    msg_count = sum(c.msgcount for c in connections)
                    result['topics'][name] = {
                        'topic': found,
                        'count': msg_count,
                    }
                else:
                    result['warnings'].append(f"Optional topic not found: {name}")

            # Calculate duration from message timestamps
            all_connections = list(reader.connections)
            if all_connections:
                min_time = float('inf')
                max_time = 0

                for connection, timestamp, _ in reader.messages():
                    min_time = min(min_time, timestamp)
                    max_time = max(max_time, timestamp)
                    # Quick scan — break after enough messages to get time range
                    # Actually, we need all messages for accurate duration,
                    # but we can use connection metadata if available

                if max_time > min_time:
                    result['duration_sec'] = (max_time - min_time) / 1e9

            # Estimate samples
            result['est_samples_10hz'] = int(result['duration_sec'] * 10)

            # Quality checks
            dur = result['duration_sec']
            if dur < MIN_DURATION_SEC:
                result['warnings'].append(
                    f"Very short session: {dur:.0f}s (minimum recommended: {MIN_DURATION_SEC}s)")
            elif dur < IDEAL_MIN_SEC:
                result['warnings'].append(
                    f"Short session: {dur:.0f}s (ideal: {IDEAL_MIN_SEC}-{IDEAL_MAX_SEC}s)")
            elif dur > IDEAL_MAX_SEC:
                result['warnings'].append(
                    f"Long session: {dur:.0f}s (ideal: {IDEAL_MIN_SEC}-{IDEAL_MAX_SEC}s)")

            if 'image' in result['topics']:
                img_count = result['topics']['image']['count']
                if img_count < MIN_IMAGE_COUNT:
                    result['warnings'].append(
                        f"Low image count: {img_count} (minimum: {MIN_IMAGE_COUNT})")

    except Exception as e:
        result['valid'] = False
        result['errors'].append(f"Failed to read bag: {e}")

    return result


def print_results(results: List[Dict]):
    """Print a formatted summary table."""
    print()
    print("╔══════════════════════════════════════════════════════════════════════════╗")
    print("║                    AlpaLite Session Verification Report                 ║")
    print("╠══════════════════════════════════════════════════════════════════════════╣")
    print()

    total_samples = 0
    valid_count = 0
    warning_count = 0

    for r in results:
        dur_min = r['duration_sec'] / 60
        status = "✅" if r['valid'] and not r['errors'] else "❌"
        if r['valid'] and r['warnings']:
            status = "⚠️ "
            warning_count += 1
        if r['valid']:
            valid_count += 1

        print(f"  {status} {r['name']}")
        print(f"     Duration:    {dur_min:.1f} min ({r['duration_sec']:.0f}s)")
        print(f"     Est. 10Hz:   ~{r['est_samples_10hz']} samples")

        # Topic summary
        topic_strs = []
        for name in ['image', 'cmd_vel', 'joy', 'imu', 'odom']:
            if name in r['topics']:
                count = r['topics'][name]['count']
                topic_strs.append(f"{name}={count}")
            elif name in ['image', 'cmd_vel']:
                topic_strs.append(f"{name}=MISSING❌")
        print(f"     Topics:      {', '.join(topic_strs)}")

        for err in r['errors']:
            print(f"     ❌ ERROR: {err}")
        for warn in r['warnings']:
            print(f"     ⚠️  {warn}")

        total_samples += r['est_samples_10hz']
        print()

    # Summary
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  Total sessions:          {len(results)}")
    print(f"  Valid sessions:          {valid_count}")
    print(f"  Sessions with warnings:  {warning_count}")
    print(f"  Invalid sessions:        {len(results) - valid_count}")
    print(f"  Total est. samples:      ~{total_samples}")
    print(f"  Target:                  10,000+")

    if total_samples >= 10000:
        print(f"  Status:                  ✅ TARGET MET ({total_samples / 10000:.1f}×)")
    elif total_samples >= 8000:
        print(f"  Status:                  ⚠️  Close to target, consider more sessions")
    else:
        needed = 10000 - total_samples
        sessions_needed = max(1, needed // 900)
        print(f"  Status:                  ❌ Need ~{needed} more samples "
              f"(~{sessions_needed} more sessions)")

    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print()

    # Session type breakdown from names
    type_counts = {}
    for r in results:
        name = r['name'].lower()
        for t in ['outer_loop', 'inner_loop', 'straight', 'recovery', 'mixed']:
            if t in name:
                type_counts[t] = type_counts.get(t, 0) + 1
                break
        else:
            type_counts['unknown'] = type_counts.get('unknown', 0) + 1

    if type_counts:
        print("  Session type breakdown:")
        target_map = {
            'outer_loop': 3, 'inner_loop': 3, 'straight': 1,
            'recovery': 3, 'mixed': 2,
        }
        for t, count in sorted(type_counts.items()):
            target = target_map.get(t, '?')
            met = "✅" if isinstance(target, int) and count >= target else "⏳"
            print(f"    {met} {t}: {count}/{target}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description='Verify AlpaLite recording sessions')
    parser.add_argument('--bag-dir', required=True,
                        help='Directory containing rosbag2 session directories')
    args = parser.parse_args()

    bag_dir = Path(args.bag_dir)
    if not bag_dir.exists():
        print(f"Error: Directory not found: {bag_dir}")
        sys.exit(1)

    # Find bags
    bags = []
    for entry in sorted(bag_dir.iterdir()):
        if entry.is_dir():
            meta = entry / 'metadata.yaml'
            if meta.exists():
                bags.append(entry)

    if not bags:
        print(f"No rosbag2 sessions found in {bag_dir}")
        print("Record some sessions first using record_session.sh")
        sys.exit(1)

    print(f"Found {len(bags)} session(s) to verify...")

    # Analyze each bag
    results = []
    for bag in bags:
        result = analyze_bag(bag)
        results.append(result)

    # Print results
    print_results(results)


if __name__ == '__main__':
    main()
