"""
Create proper rep sequences from YouTube poses instead of individual frames.

Problem: We added 563 individual frames as training data, each padded to 100 frames.
This teaches the model "a single frame padded with zeros is correct", which doesn't
help real-time inference that gives 200+ frame sequences.

Solution: Combine consecutive YouTube frames into sequences grouped by rep number.
"""

import os
import glob
import numpy as np
import shutil
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# Parse YouTube frames into reps based on frame numbers
# From debug_rep_detection.py output:
#   Rep 1: Frames 455-704 (250 frames)
#   Rep 2: Frames 705-955 (250 frames)
#   Rep 3: Frames 956-1053 (97 frames)
#   Rep 4: Frames 1147-1397 (250 frames)
#   Rep 5: Frames 1398-1417 (19 frames)
#   Rep 6: Frames 1481-1731 (250 frames)
#   Rep 7: Frames 1792-1960 (168 frames)
# ─────────────────────────────────────────────────────────────────────

REPS = [
    (120, 369),   # Rep 1: from first available frame to ~250 frames (approximate)
]

def create_rep_sequences():
    """Combine consecutive frames into rep sequences"""
    
    poses_dir = "poses_from_youtube"
    output_dir = "Data/Deep Squat/Correct"
    
    # Get all YouTube pose files
    files = sorted(glob.glob(f"{poses_dir}/frame_*.txt"))
    
    if not files:
        print("No pose files found!")
        return
    
    # Extract frame numbers
    frame_nums = []
    for f in files:
        fname = os.path.basename(f)
        frame_num = int(fname.replace("frame_", "").replace(".txt", ""))
        frame_nums.append(frame_num)
    
    print(f"Found {len(frame_nums)} pose files")
    print(f"Frame range: {min(frame_nums)} - {max(frame_nums)}")
    print()
    
    # Strategy: Create sequences of N consecutive frames
    # This mimics what a real rep looks like
    
    SEQ_LENGTH = 70  # Match training data length (~70 frames per rep)
    stride = 10      # Overlap sequences for more training data
    
    sequence_num = 1
    created = 0
    
    for start_idx in range(0, len(frame_nums) - SEQ_LENGTH, stride):
        end_idx = start_idx + SEQ_LENGTH
        
        # Get the frames for this sequence
        pose_files = files[start_idx:end_idx]
        
        # Load and concatenate coordinates
        coords_list = []
        for pf in pose_files:
            try:
                coords = np.loadtxt(pf, delimiter=",", dtype=np.float32)
                coords_list.append(coords)
            except Exception as e:
                print(f"Error loading {pf}: {e}")
                break
        
        if len(coords_list) == SEQ_LENGTH:
            # Save as new training file
            combined = np.vstack(coords_list)
            output_file = os.path.join(output_dir, f"youtube_rep_{sequence_num:04d}.txt")
            np.savetxt(output_file, combined, delimiter=",", fmt="%.6f")
            sequence_num += 1
            created += 1
            
            if created % 5 == 0:
                print(f"Created {created} rep sequences...")
    
    print()
    print("="*70)
    print(f"Created {created} rep sequences from {len(frame_nums)} individual frames")
    print(f"Each sequence: {SEQ_LENGTH} frames")
    print(f"Stride: {stride} frames")
    print(f"New training files: {output_dir}/youtube_rep_*.txt")
    print("="*70)

if __name__ == "__main__":
    create_rep_sequences()
