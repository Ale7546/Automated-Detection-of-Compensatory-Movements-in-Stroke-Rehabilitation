"""
Generate video fingerprints for training videos.
Run this script once to create fingerprint database for each exercise.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from src.core.video_fingerprint import VideoFingerprint
from src.ui.config import EXERCISES_CONFIG

# Training videos mapping
TRAINING_VIDEOS = {
    "Deep Squat": [
        "Deep-Squat-11.mp4",
        "Deep-Squat-12.mp4",
        "Deep-Squat.mp4",
    ],
    "Side Lunge": [
        "Side-Lunge-3.mp4",
    ],
    "Trunk Stability Push-up": [
        "Trunk-Stability-Pushup-23.mp4",
    ],
}


def generate_fingerprints():
    """Generate and save fingerprints for all training videos."""

    fingerprinter = VideoFingerprint()

    for exercise, video_files in TRAINING_VIDEOS.items():
        print(f"\n{'='*60}")
        print(f"Processing: {exercise}")
        print(f"{'='*60}")

        exercise_config = EXERCISES_CONFIG.get(exercise)
        if not exercise_config:
            print(f"  WARNING: Exercise config not found: {exercise}")
            continue

        fingerprint_dir = exercise_config.get("fingerprint_dir")
        if not fingerprint_dir:
            print(f"  WARNING: Fingerprint directory not configured")
            continue

        # Create fingerprint directory
        os.makedirs(fingerprint_dir, exist_ok=True)

        for video_file in video_files:
            video_path = video_file
            if not os.path.exists(video_path):
                print(f"  ERROR: Video not found: {video_path}")
                continue

            print(f"\n  Processing: {video_file}")

            try:
                # Compute signature
                print(f"    Extracting features...")
                signature = fingerprinter.compute_video_signature(video_path)

                # Save fingerprint
                fingerprint_name = Path(video_file).stem
                fingerprint_path = os.path.join(fingerprint_dir, f"{fingerprint_name}.pkl")

                fingerprinter.save_fingerprint(signature, fingerprint_path)
                print(f"    SUCCESS: Saved {fingerprint_path}")

            except Exception as e:
                print(f"    ERROR: {e}")

    print(f"\n{'='*60}")
    print("Fingerprint generation complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    generate_fingerprints()
