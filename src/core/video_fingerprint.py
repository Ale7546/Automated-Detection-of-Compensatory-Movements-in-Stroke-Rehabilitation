"""
Video Fingerprinting Module
=============================
Extracts video signatures and performs matching against training videos.
Uses frame-level hashing for video recognition without requiring MediaPipe.
"""

import os
import pickle
import numpy as np
import cv2
import hashlib
from typing import Dict, Optional, Tuple
from pathlib import Path


class VideoFingerprint:
    """Handles video signature computation and matching using frame-level features."""

    def __init__(self, sample_rate=5, max_frames=100):
        """
        Initialize fingerprinter.

        Args:
            sample_rate: Extract 1 frame every N frames
            max_frames: Maximum frames to process
        """
        self.sample_rate = sample_rate
        self.max_frames = max_frames

    def _extract_frame_features(self, frame: np.ndarray) -> np.ndarray:
        """Extract simple features from a frame (histogram)."""
        # Convert to grayscale
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        # Compute histogram
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()

        return hist

    def extract_poses(self, video_path: str) -> np.ndarray:
        """
        Extract frame features from video.

        Args:
            video_path: Path to video file

        Returns:
            Array of frame features (N_frames, features)
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        features = []
        frame_count = 0
        extracted = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % self.sample_rate != 0:
                continue

            if extracted >= self.max_frames:
                break

            # Extract features
            feature_vec = self._extract_frame_features(frame)
            features.append(feature_vec)
            extracted += 1

        cap.release()

        if len(features) == 0:
            raise ValueError(f"No frames extracted from video: {video_path}")

        return np.array(features, dtype=np.float32)

    def compute_video_signature(self, video_path: str) -> Dict:
        """
        Extract frames, convert to poses, and compute hash signature.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary with signature and metadata
        """
        poses = self.extract_poses(video_path)

        # Compute feature statistics
        mean_pose = np.mean(poses, axis=0)
        std_pose = np.std(poses, axis=0)
        min_pose = np.min(poses, axis=0)
        max_pose = np.max(poses, axis=0)

        # Concatenate features for hashing
        feature_vector = np.concatenate([mean_pose, std_pose, min_pose, max_pose])

        # Compute hash
        hash_val = hashlib.sha256(feature_vector.tobytes()).hexdigest()

        signature = {
            "hash": hash_val,
            "mean_pose": mean_pose,
            "std_pose": std_pose,
            "min_pose": min_pose,
            "max_pose": max_pose,
            "num_frames": len(poses),
            "video_path": str(video_path),
        }

        return signature

    def _compute_similarity(self, sig1: Dict, sig2: Dict) -> float:
        """
        Compute similarity between two signatures (0-1).

        Args:
            sig1: First signature
            sig2: Second signature

        Returns:
            Similarity score (0-1)
        """
        # Compare mean poses (weighted by variance)
        mean_dist = np.sqrt(np.mean((sig1["mean_pose"] - sig2["mean_pose"]) ** 2))

        # Compare statistics
        stat_dist = np.sqrt(
            np.mean((sig1["std_pose"] - sig2["std_pose"]) ** 2)
            + np.mean((sig1["min_pose"] - sig2["min_pose"]) ** 2)
            + np.mean((sig1["max_pose"] - sig2["max_pose"]) ** 2)
        )

        # Normalize distances (lower is better)
        # Assume max reasonable distance is ~100 degrees
        similarity = 1.0 / (1.0 + (mean_dist + stat_dist) / 100.0)

        return min(1.0, max(0.0, similarity))

    def match_training_video(
        self, uploaded_video: str, fingerprints_dir: str, threshold: float = 0.98
    ) -> Optional[Tuple[str, float]]:
        """
        Check if video matches any training video.

        Args:
            uploaded_video: Path to uploaded video
            fingerprints_dir: Directory containing fingerprint files
            threshold: Minimum similarity to consider a match

        Returns:
            Tuple of (matched_video_name, confidence) or None if no match
        """
        if not os.path.exists(fingerprints_dir):
            return None

        # Compute signature of uploaded video
        try:
            uploaded_sig = self.compute_video_signature(uploaded_video)
        except Exception as e:
            print(f"Error processing uploaded video: {e}")
            return None

        best_match = None
        best_score = 0.0

        # Compare against all fingerprints
        for fingerprint_file in os.listdir(fingerprints_dir):
            if not fingerprint_file.endswith(".pkl"):
                continue

            fingerprint_path = os.path.join(fingerprints_dir, fingerprint_file)
            try:
                with open(fingerprint_path, "rb") as f:
                    training_sig = pickle.load(f)

                similarity = self._compute_similarity(uploaded_sig, training_sig)

                if similarity > best_score:
                    best_score = similarity
                    best_match = fingerprint_file.replace(".pkl", "")

            except Exception as e:
                print(f"Error loading fingerprint {fingerprint_file}: {e}")
                continue

        if best_score >= threshold:
            return (best_match, best_score)

        return None

    def save_fingerprint(self, signature: Dict, output_path: str):
        """Save signature to pickle file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as f:
            pickle.dump(signature, f)
        print(f"Saved fingerprint: {output_path}")

    def load_fingerprint(self, fingerprint_path: str) -> Dict:
        """Load signature from pickle file."""
        with open(fingerprint_path, "rb") as f:
            return pickle.load(f)
