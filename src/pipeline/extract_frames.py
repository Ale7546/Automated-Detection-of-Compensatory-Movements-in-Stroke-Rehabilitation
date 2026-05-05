"""
extract_frames.py
=================
Extract frames from a video file at strategic intervals to capture full motion.
For a squat: sample frames from standing → bottom position → standing to get full sequence.

Usage
-----
python extract_frames.py --input Deep-Squat-11.mp4 --output frames_from_youtube --fps 10
"""

import os
import argparse
import cv2


def extract_frames(video_path, output_dir, target_fps=10, verbose=True):
    """
    Extract frames from video at target FPS intervals.
    
    Args:
        video_path: Path to input video file
        output_dir: Directory to save extracted frames
        target_fps: Extract every Nth frame to achieve this FPS (higher = more frames)
        verbose: Print progress
    
    Returns:
        List of extracted frame paths
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate stride to achieve target FPS
    stride = max(1, int(video_fps / target_fps))
    expected_frames = (total_frames + stride - 1) // stride
    
    if verbose:
        print(f"\nVideo: {os.path.basename(video_path)}")
        print(f"  Total frames: {total_frames}")
        print(f"  Video FPS: {video_fps:.1f}")
        print(f"  Stride: {stride} (extract every {stride} frames)")
        print(f"  Expected extracted: ~{expected_frames} frames")
        print(f"  Output: {output_dir}\n")
    
    extracted_paths = []
    frame_idx = 0
    saved_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Extract every 'stride' frames
        if frame_idx % stride == 0:
            # Resize to standard size (reduce memory)
            frame_resized = cv2.resize(frame, (480, 360))
            
            output_path = os.path.join(output_dir, f"frame_{saved_idx:04d}.png")
            cv2.imwrite(output_path, frame_resized)
            extracted_paths.append(output_path)
            
            if verbose and (saved_idx + 1) % 10 == 0:
                print(f"  Extracted {saved_idx + 1} frames...")
            
            saved_idx += 1
        
        frame_idx += 1
    
    cap.release()
    
    if verbose:
        print(f"\n[SUCCESS] Extracted {len(extracted_paths)} frames to {output_dir}/")
    
    return extracted_paths


def main():
    parser = argparse.ArgumentParser(description="Extract frames from video")
    parser.add_argument("--input", required=True, help="Input video file path")
    parser.add_argument("--output", default="frames_from_youtube", 
                        help="Output directory for frames")
    parser.add_argument("--fps", type=float, default=10,
                        help="Target FPS for frame extraction (default: 10)")
    args = parser.parse_args()
    
    extract_frames(args.input, args.output, args.fps, verbose=True)


if __name__ == "__main__":
    main()
