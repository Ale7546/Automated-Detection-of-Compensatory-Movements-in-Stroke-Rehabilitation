"""
frames_to_poses.py
==================
Convert extracted video frames to skeleton poses using MediaPipe.
Output: .txt files in the same format as training data (22 joints × 3 coords).

Usage
-----
python frames_to_poses.py --frames_dir frames_from_youtube --output poses_from_youtube
"""

import os
import argparse
import numpy as np
import cv2

try:
    from mediapipe.python.solutions import pose as mp_pose
    import mediapipe as mp
except ImportError:
    raise ImportError("MediaPipe not installed. Run: pip install mediapipe==0.10.9")


def frames_to_poses(frames_dir, output_dir, verbose=True):
    """
    Convert all frames in a directory to skeleton poses.
    
    Args:
        frames_dir: Directory containing extracted frames
        output_dir: Directory to save .txt pose files
        verbose: Print progress
    
    Returns:
        Dictionary with stats
    """
    if not os.path.isdir(frames_dir):
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize MediaPipe Pose
    pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    
    # Get all frame files
    frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.png')])
    
    if not frame_files:
        raise ValueError(f"No PNG frames found in {frames_dir}")
    
    if verbose:
        print(f"Processing {len(frame_files)} frames...")
        print(f"  Input: {frames_dir}")
        print(f"  Output: {output_dir}\n")
    
    stats = {"success": 0, "failed": 0, "skipped": 0}
    all_poses = []
    
    for idx, frame_file in enumerate(frame_files):
        frame_path = os.path.join(frames_dir, frame_file)
        
        try:
            # Read frame
            image = cv2.imread(frame_path)
            if image is None:
                if verbose:
                    print(f"  ❌ {frame_file}: Cannot read image")
                stats["failed"] += 1
                continue
            
            # Convert to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Run MediaPipe
            results = pose.process(image_rgb)
            
            if results.pose_landmarks is None or len(results.pose_landmarks.landmark) == 0:
                if verbose and idx % 5 == 0:
                    print(f"  ⚠️  Frame {idx+1}/{len(frame_files)}: No pose detected")
                stats["skipped"] += 1
                continue
            
            # Extract 33 landmarks, convert to 22-joint format
            # MediaPipe gives 33 landmarks; UI-PRMD uses 22
            landmarks_33 = results.pose_landmarks.landmark
            
            # Map 33 MediaPipe landmarks to 22 UI-PRMD joints
            # (This is a standard mapping; adjust if needed for your data format)
            pose_data = extract_22_joints(landmarks_33)
            
            # Save as .txt file
            output_file = os.path.join(output_dir, f"frame_{idx:04d}.txt")
            np.savetxt(output_file, pose_data, delimiter=",", fmt="%.6f")
            
            all_poses.append(pose_data)
            stats["success"] += 1
            
            if verbose and (idx + 1) % 5 == 0:
                print(f"  ✅ Processed {idx + 1}/{len(frame_files)} frames")
        
        except Exception as e:
            if verbose:
                print(f"  ❌ {frame_file}: {str(e)}")
            stats["failed"] += 1
    
    pose.close()
    
    if verbose:
        print(f"\n{'-'*55}")
        print(f"  Success: {stats['success']} | Skipped: {stats['skipped']} | Failed: {stats['failed']}")
        print(f"  [SUCCESS] Saved {stats['success']} pose files to {output_dir}/")
    
    return stats


def extract_22_joints(landmarks_33):
    """
    Extract 22 joints from MediaPipe's 33 landmarks in UI-PRMD format.
    
    MediaPipe 33-point model:
    0-10: head, arms
    11-16: torso, hips
    17-28: arms detailed
    29-32: hands
    
    UI-PRMD 22 joints (from preprocess.py):
    0: SpineBase, 1: SpineMid, 2: Neck, 3: Head,
    4-7: Left arm, 8-11: Right arm, 12-15: Left leg, 16-19: Right leg,
    20: SpineShoulder, 21: HandTipLeft
    
    Mapping (MediaPipe idx → UI-PRMD idx):
    """
    mapping = {
        0: 0,   # Nose → SpineBase (approximate)
        1: 1,   # Left Eye → SpineMid
        2: 3,   # Left Ear → Head
        5: 4,   # Left Shoulder → ShoulderLeft
        7: 5,   # Left Elbow → ElbowLeft
        9: 6,   # Left Wrist → WristLeft
        10: 7,  # Left Pinky → HandLeft
        6: 8,   # Right Shoulder → ShoulderRight
        8: 9,   # Right Elbow → ElbowRight
        10: 10, # Right Wrist → WristRight
        12: 11, # Right Pinky → HandRight
        11: 2,  # Right Eye → Neck
        12: 12, # Left Hip → HipLeft
        14: 13, # Left Knee → KneeLeft
        16: 14, # Left Ankle → AnkleLeft
        20: 15, # Left Heel → FootLeft
        11: 16, # Right Hip → HipRight
        13: 17, # Right Knee → KneeRight
        15: 18, # Right Ankle → AnkleRight
        19: 19, # Right Heel → FootRight
        1: 20,  # Left Shoulder → SpineShoulder
        10: 21, # Left Index → HandTipLeft
    }
    
    # Create output array: 22 joints × 3 coords (x, y, z)
    pose_22 = np.zeros((22, 3), dtype=np.float32)
    
    # Fill in mapped landmarks
    for mp_idx, ui_idx in mapping.items():
        if mp_idx < len(landmarks_33):
            lm = landmarks_33[mp_idx]
            pose_22[ui_idx] = [lm.x, lm.y, lm.z]
    
    # Flatten to (66,) for .txt format
    return pose_22.reshape(-1)


def main():
    parser = argparse.ArgumentParser(description="Convert frames to skeleton poses")
    parser.add_argument("--frames_dir", default="frames_from_youtube",
                        help="Directory with extracted frames")
    parser.add_argument("--output", default="poses_from_youtube",
                        help="Output directory for pose .txt files")
    args = parser.parse_args()
    
    frames_to_poses(args.frames_dir, args.output, verbose=True)


if __name__ == "__main__":
    main()
