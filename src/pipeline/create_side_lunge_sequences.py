"""
Create training sequences from Side-Lunge-3 poses
Using 70-frame windows with 10-frame stride
"""

import os
import glob
import numpy as np

def create_side_lunge_sequences():
    """Combine consecutive frames into rep sequences for Side-Lunge"""
    
    poses_dir = "data/poses/Side-Lunge-3"
    output_dir = "Data/Side Lunge/Correct"
    
    # Get all pose files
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
    SEQ_LENGTH = 70  # 70-frame windows
    stride = 10      # 10-frame stride for overlap
    
    os.makedirs(output_dir, exist_ok=True)
    
    sequence_num = 1
    created = 0
    
    print(f"Creating sequences with window size {SEQ_LENGTH} and stride {stride}...")
    
    for start_idx in range(0, len(frame_nums) - SEQ_LENGTH + 1, stride):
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
            output_file = os.path.join(output_dir, f"side_lunge_rep_{sequence_num:04d}.txt")
            np.savetxt(output_file, combined, delimiter=",", fmt="%.6f")
            sequence_num += 1
            created += 1
            
            if created % 5 == 0:
                print(f"  Created {created} rep sequences...")
    
    print()
    print("="*70)
    print(f"Created {created} rep sequences from {len(frame_nums)} individual frames")
    print(f"Each sequence: {SEQ_LENGTH} frames × 66 coordinates")
    print(f"Stride: {stride} frames")
    print(f"Output: {output_dir}/side_lunge_rep_*.txt")
    print("="*70)

if __name__ == "__main__":
    create_side_lunge_sequences()
