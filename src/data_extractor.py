"""
Data Extractor: Extracts frames from NTHU dataset videos and labels them
using the per-frame annotation files (_drowsiness.txt).
"""
import os
import cv2
import glob
import re
import json
from tqdm import tqdm
from src.config import (
    TRAINING_DIR, EVALUATION_DIR, TESTING_DIR, TEST_LABELS_DIR,
    DROWSY_DIR, NON_DROWSY_DIR, OUTPUTS_DIR,
    FRAME_SAMPLE_RATE, IMG_SIZE, MAX_FRAMES_PER_VIDEO, SCENARIOS
)


def find_annotation_file(video_path, annotation_dir=None):
    """
    Find the matching drowsiness annotation file for a given video.
    Handles different naming conventions across training/eval/testing splits.
    """
    video_dir = os.path.dirname(video_path)
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # --- Training dataset: annotations in same folder ---
    # Video: yawning.avi → Annotation: 001_yawning_drowsiness.txt
    if annotation_dir is None:
        annotation_dir = video_dir

    # Try pattern 1: {subject}_{videoname}_drowsiness.txt (training)
    parent_parts = video_dir.replace("\\", "/").split("/")
    subject_id = None
    for part in parent_parts:
        if re.match(r"^\d{3}$", part):
            subject_id = part
            break

    if subject_id:
        # Training format
        ann_path = os.path.join(annotation_dir, f"{subject_id}_{video_name}_drowsiness.txt")
        if os.path.exists(ann_path):
            return ann_path

    # Try pattern 2: same name with _drowsiness suffix (evaluation)
    ann_path = os.path.join(annotation_dir, f"{video_name}_drowsiness.txt")
    if os.path.exists(ann_path):
        return ann_path

    # Try pattern 3: mixing format (evaluation/testing)
    # Video: 004_glasses_mix.mp4 → 004_glasses_mixing_drowsiness.txt
    mix_name = video_name.replace("_mix", "_mixing")
    ann_path = os.path.join(annotation_dir, f"{mix_name}_drowsiness.txt")
    if os.path.exists(ann_path):
        return ann_path

    return None


def read_annotation(ann_path):
    """
    Read per-frame annotation file.
    Each character in the file is a label for one frame (0 or 1).
    """
    with open(ann_path, "r") as f:
        content = f.read().strip()
    # Filter to only valid digits
    labels = [int(c) for c in content if c in "01"]
    return labels


def get_scenario_from_path(path):
    """Extract the scenario name from a file path."""
    path_lower = path.replace("\\", "/").lower()
    if "sunglasses" in path_lower and "night" not in path_lower:
        return "sunglasses"
    elif "nightglasses" in path_lower or "night_glasses" in path_lower:
        return "nightglasses"
    elif "night_noglasses" in path_lower or "nightnoglasses" in path_lower:
        return "night_noglasses"
    elif "noglasses" in path_lower or "no_glasses" in path_lower:
        return "noglasses"
    elif "glasses" in path_lower:
        return "glasses"
    return "unknown"


def collect_all_videos():
    """
    Scan all dataset splits and collect video paths with their annotation files.
    Returns a list of dicts: {video_path, annotation_path, split, scenario}
    """
    video_entries = []

    # --- 1. Training Dataset (sparse videos) ---
    if os.path.exists(TRAINING_DIR):
        for video_path in glob.glob(os.path.join(TRAINING_DIR, "**", "*.avi"), recursive=True):
            ann_path = find_annotation_file(video_path)
            if ann_path:
                video_entries.append({
                    "video_path": video_path,
                    "annotation_path": ann_path,
                    "split": "training",
                    "scenario": get_scenario_from_path(video_path)
                })

    # --- 2. Evaluation Dataset (complete videos with annotations in same folder) ---
    if os.path.exists(EVALUATION_DIR):
        for video_path in glob.glob(os.path.join(EVALUATION_DIR, "**", "*.mp4"), recursive=True):
            ann_path = find_annotation_file(video_path)
            if ann_path:
                video_entries.append({
                    "video_path": video_path,
                    "annotation_path": ann_path,
                    "split": "evaluation",
                    "scenario": get_scenario_from_path(video_path)
                })

    # --- 3. Testing Dataset (videos in root, labels in test_label_txt subfolders) ---
    if os.path.exists(TESTING_DIR):
        for video_path in glob.glob(os.path.join(TESTING_DIR, "*.mp4")):
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            scenario = get_scenario_from_path(video_name)

            # Search in the correct scenario subfolder of test_label_txt
            found = False
            for scenario_folder in os.listdir(TEST_LABELS_DIR):
                scenario_dir = os.path.join(TEST_LABELS_DIR, scenario_folder)
                if not os.path.isdir(scenario_dir):
                    continue
                ann_path = find_annotation_file(video_path, scenario_dir)
                if ann_path:
                    video_entries.append({
                        "video_path": video_path,
                        "annotation_path": ann_path,
                        "split": "testing",
                        "scenario": get_scenario_from_path(video_path)
                    })
                    found = True
                    break

    return video_entries


def extract_frames_from_video(entry, stats):
    """
    Extract frames from a single video, label them, and save to disk.
    """
    video_path = entry["video_path"]
    ann_path = entry["annotation_path"]
    scenario = entry["scenario"]
    split = entry["split"]

    # Read annotation labels
    labels = read_annotation(ann_path)
    if not labels:
        return

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARNING] Cannot open: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Sample every Nth frame
        if frame_idx % FRAME_SAMPLE_RATE != 0:
            frame_idx += 1
            continue

        # Check if we have a label for this frame
        if frame_idx >= len(labels):
            break

        # Safety cap
        if saved_count >= MAX_FRAMES_PER_VIDEO:
            break

        label = labels[frame_idx]

        # Resize frame
        frame_resized = cv2.resize(frame, IMG_SIZE)

        # Determine output directory
        if label == 1:
            out_dir = DROWSY_DIR
            stats["drowsy"] += 1
        else:
            out_dir = NON_DROWSY_DIR
            stats["non_drowsy"] += 1

        # Save frame with unique name
        filename = f"{split}_{video_name}_{scenario}_f{frame_idx:06d}.jpg"
        out_path = os.path.join(out_dir, filename)
        cv2.imwrite(out_path, frame_resized)
        saved_count += 1

        # Track per-scenario stats
        stats["scenarios"][scenario] = stats["scenarios"].get(scenario, {"drowsy": 0, "non_drowsy": 0})
        if label == 1:
            stats["scenarios"][scenario]["drowsy"] += 1
        else:
            stats["scenarios"][scenario]["non_drowsy"] += 1

        frame_idx += 1

    cap.release()
    stats["videos_processed"] += 1


def extract_all_frames():
    """
    Main extraction function. Scans all videos and extracts labeled frames.
    """
    print("=" * 60)
    print("  NTHU Dataset Frame Extraction")
    print("=" * 60)

    # Collect all videos
    print("\n[1/3] Scanning for videos and annotations...")
    entries = collect_all_videos()
    print(f"  Found {len(entries)} videos with matching annotations")

    # Show breakdown
    splits = {}
    scenarios = {}
    for e in entries:
        splits[e["split"]] = splits.get(e["split"], 0) + 1
        scenarios[e["scenario"]] = scenarios.get(e["scenario"], 0) + 1

    print(f"\n  By split:    {splits}")
    print(f"  By scenario: {scenarios}")

    if not entries:
        print("\n[ERROR] No videos found! Check dataset paths in config.py")
        return None

    # Extract frames
    print(f"\n[2/3] Extracting frames (sampling every {FRAME_SAMPLE_RATE}th frame)...")
    stats = {
        "drowsy": 0,
        "non_drowsy": 0,
        "videos_processed": 0,
        "total_videos": len(entries),
        "scenarios": {}
    }

    for entry in tqdm(entries, desc="Processing videos"):
        extract_frames_from_video(entry, stats)

    # Summary
    total = stats["drowsy"] + stats["non_drowsy"]
    print(f"\n[3/3] Extraction Complete!")
    print(f"  Total frames extracted: {total:,}")
    print(f"  Drowsy frames:         {stats['drowsy']:,} ({100*stats['drowsy']/max(total,1):.1f}%)")
    print(f"  Non-drowsy frames:     {stats['non_drowsy']:,} ({100*stats['non_drowsy']/max(total,1):.1f}%)")
    print(f"  Videos processed:      {stats['videos_processed']}/{stats['total_videos']}")

    print(f"\n  Per-scenario breakdown:")
    for sc, counts in stats["scenarios"].items():
        sc_total = counts["drowsy"] + counts["non_drowsy"]
        print(f"    {sc:20s}: {sc_total:5d} frames  (drowsy: {counts['drowsy']}, alert: {counts['non_drowsy']})")

    # Save stats
    stats_path = os.path.join(OUTPUTS_DIR, "extraction_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Stats saved to: {stats_path}")

    return stats


if __name__ == "__main__":
    extract_all_frames()
