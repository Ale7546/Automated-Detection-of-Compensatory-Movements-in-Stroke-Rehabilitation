import os
import cv2
import numpy as np
import mediapipe as mp
from utils import JOINT_PARENTS, normalize_skeleton, compute_bone_features

class VideoPoseExtractor:
    """
    Extracts 2D/3D skeleton keypoints from uploaded exercise video using MediaPipe Pose,
    maps them to 25 Kinect joints, and draws skeletal overlays on video frames.
    """
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def process_video(self, video_path, output_annotated_path=None, target_frames=64):
        """
        Processes an input video file:
        - Extracts 3D skeletal landmarks per frame.
        - Maps MediaPipe 33 landmarks to Kinect 25 joints schema.
        - Annotates video frames with skeletal pose.
        - Formats feature tensor (64, 25, 6) for ST-GCN inference.

        Returns:
            annotated_video_path (str)
            X_tensor (np.ndarray of shape (64, 25, 6))
            extracted_frames (list of np.ndarray annotated frames)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        raw_skeletons = []
        annotated_frames = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)

            # Draw 2D pose landmarks on frame
            annotated_frame = frame_rgb.copy()
            if results.pose_landmarks:
                self.mp_drawing.draw_landmarks(
                    annotated_frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
                )

                # Extract 3D landmarks (x, y, z)
                landmarks = results.pose_world_landmarks.landmark
                lm_array = np.array([[lm.x, lm.y, lm.z] for lm in landmarks]) # (33, 3)
                
                # Map 33 MP landmarks -> 25 Kinect joints
                kinect_25 = self._map_mp_to_kinect25(lm_array)
                raw_skeletons.append(kinect_25)
            else:
                # Fallback zero skeleton if un-detected
                raw_skeletons.append(np.zeros((25, 3)))

            annotated_frames.append(annotated_frame)

        cap.release()
        pose.close()

        if len(raw_skeletons) == 0:
            raise ValueError("No frames or pose landmarks detected in video.")

        raw_seq = np.array(raw_skeletons) # (T, 25, 3)

        # Resample sequence length to target_frames (64)
        T_orig = len(raw_seq)
        if T_orig != target_frames:
            indices = np.linspace(0, T_orig - 1, target_frames).astype(int)
            resampled_seq = raw_seq[indices]
        else:
            resampled_seq = raw_seq

        # Preprocessing matching dataset pipeline:
        # 1. Normalize relative to SpineBase
        norm_seq = normalize_skeleton(resampled_seq) # (64, 25, 3)

        # 2. Compute bone vectors
        bone_seq = compute_bone_features(norm_seq)   # (64, 25, 3)

        # 3. Concatenate position + bone features -> (64, 25, 6)
        X_tensor = np.concatenate([norm_seq, bone_seq], axis=-1)

        # Save annotated video if requested
        if output_annotated_path and len(annotated_frames) > 0:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_annotated_path, fourcc, fps, (width, height))
            for f in annotated_frames:
                out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            out.release()

        return X_tensor, annotated_frames

    def _map_mp_to_kinect25(self, mp33):
        """
        Maps MediaPipe 33 landmarks to Kinect v2 25 joints.
        """
        k25 = np.zeros((25, 3))

        # MediaPipe landmark indices
        NOSE = 0
        L_SHOULDER, R_SHOULDER = 11, 12
        L_ELBOW, R_ELBOW = 13, 14
        L_WRIST, R_WRIST = 15, 16
        L_PINKY, R_PINKY = 17, 18
        L_INDEX, R_INDEX = 19, 20
        L_THUMB, R_THUMB = 21, 22
        L_HIP, R_HIP = 23, 24
        L_KNEE, R_KNEE = 25, 26
        L_ANKLE, R_ANKLE = 27, 28
        L_HEEL, R_HEEL = 29, 30
        L_FOOT, R_FOOT = 31, 32

        # Spine Base (0) = midpoint of hips
        k25[0] = (mp33[L_HIP] + mp33[R_HIP]) / 2.0
        # Spine Shoulder (20) = midpoint of shoulders
        k25[20] = (mp33[L_SHOULDER] + mp33[R_SHOULDER]) / 2.0
        # Spine Mid (1) = midpoint of SpineBase and SpineShoulder
        k25[1] = (k25[0] + k25[20]) / 2.0
        # Neck (2) = midpoint of SpineShoulder and Nose
        k25[2] = (k25[20] + mp33[NOSE]) / 2.0
        # Head (3) = Nose
        k25[3] = mp33[NOSE]

        # Left Arm
        k25[4] = mp33[L_SHOULDER]
        k25[5] = mp33[L_ELBOW]
        k25[6] = mp33[L_WRIST]
        k25[7] = mp33[L_PINKY]

        # Right Arm
        k25[8] = mp33[R_SHOULDER]
        k25[9] = mp33[R_ELBOW]
        k25[10] = mp33[R_WRIST]
        k25[11] = mp33[R_PINKY]

        # Left Leg
        k25[12] = mp33[L_HIP]
        k25[13] = mp33[L_KNEE]
        k25[14] = mp33[L_ANKLE]
        k25[15] = mp33[L_FOOT]

        # Right Leg
        k25[16] = mp33[R_HIP]
        k25[17] = mp33[R_KNEE]
        k25[18] = mp33[R_ANKLE]
        k25[19] = mp33[R_FOOT]

        # Hand tips & thumbs
        k25[21] = mp33[L_INDEX]
        k25[22] = mp33[L_THUMB]
        k25[23] = mp33[R_INDEX]
        k25[24] = mp33[R_THUMB]

        return k25
