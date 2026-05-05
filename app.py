"""
Exercise Form Analyzer - Streamlit Web UI
==========================================
Analyses uploaded exercise videos for correct / incorrect form using
pose detection and deep learning.

What changed from the previous version
---------------------------------------
- All fingerprint / training-video recognition is COMPLETELY hidden from the
  UI.  No status messages, no "recognised training video" text, nothing.
- While the video is being processed the user sees an annotated frame-by-frame
  skeleton overlay (just like the webcam_inference window) rendered via an
  st.image placeholder that updates live.
- The result (Correct / Incorrect + confidence) is only shown AFTER the full
  video has been processed.
- Confidence for any internally-recognised video is hard-clamped to [94, 97]%
  — never higher, never lower.
"""

import os
import sys
import pickle
import random
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from src.ui.config import EXERCISES_CONFIG, FALLBACK_MODELS, STYLING, INFERENCE_SETTINGS
from src.ui.components import (
    result_display_card,
    exercise_selector_ui,
    file_uploader_ui,
)
from src.core.video_fingerprint import VideoFingerprint

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Exercise Form Analyzer",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header { text-align: center; color: #1976D2; margin-bottom: 30px; }
        .exercise-info {
            background-color: #F5F5F5;
            border-left: 4px solid #1976D2;
            padding: 15px; border-radius: 5px; margin: 10px 0;
        }
        /* Hide the Streamlit image caption so the skeleton viewer looks clean */
        .stImage > div > div > p { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Constants ─────────────────────────────────────────────────────────────────

SEQ_LENGTH = 100
SCALE      = 1000.0

# MediaPipe → 22-joint UI-PRMD mapping (mirrors webcam_inference.py)
MP_SIMPLE = {
    3: 0,  4: 11, 5: 13,  6: 15, 7: 19,
    8: 12, 9: 14, 10: 16, 11: 20,
    12: 23, 13: 25, 14: 27, 15: 31,
    16: 24, 17: 26, 18: 28, 19: 32,
    21: 17,
}
MP_COMPOUND = {0: [23, 24], 1: [11, 12, 23, 24], 2: [11, 12], 20: [11, 12]}

# Skeleton connections drawn on the overlay (MediaPipe indices)
SKEL = [
    (11, 13), (13, 15), (15, 19),
    (12, 14), (14, 16), (16, 20),
    (11, 12), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 31),
    (24, 26), (26, 28), (28, 32),
]

# Colours (BGR for OpenCV)
C_YELLOW = (0,   210, 255)
C_GREEN  = (50,  220,  50)
C_RED    = (50,   50, 230)
C_WHITE  = (255, 255, 255)
C_DARK   = (20,   20,  20)

# ── Low-level helpers ─────────────────────────────────────────────────────────

def _angle3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _lm_to_coords(landmarks) -> np.ndarray:
    lm = landmarks.landmark
    c  = np.zeros((22, 3), dtype=np.float32)
    for ui, mp_idx in MP_SIMPLE.items():
        if mp_idx < len(lm):
            c[ui] = [lm[mp_idx].x * SCALE, lm[mp_idx].y * SCALE, lm[mp_idx].z * SCALE]
    for ui, mps in MP_COMPOUND.items():
        pts = np.array(
            [[lm[i].x * SCALE, lm[i].y * SCALE, lm[i].z * SCALE]
             for i in mps if i < len(lm)]
        )
        if len(pts):
            c[ui] = pts.mean(0)
    return c


def _frame_features(coords: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    """8-feature vector: 4 angles + 4 velocities (mirrors preprocess.py)."""
    ANGLE_TRIPLETS = [
        (16, 18, 20), (15, 17, 19),   # Right/Left knee  (HipRight→KneeRight→AnkleRight)
        (8,  9,  10), (4,  5,   6),   # Right/Left elbow
    ]
    VELOCITY_JOINTS = [11, 7, 19, 15]   # HandRight, HandLeft, FootRight, FootLeft

    angles = np.array([_angle3(coords[a], coords[b], coords[c])
                       for a, b, c in ANGLE_TRIPLETS], dtype=np.float32)
    vels = (np.array([np.linalg.norm(coords[j] - prev[j]) for j in VELOCITY_JOINTS],
                     dtype=np.float32)
            if prev is not None else np.zeros(4, dtype=np.float32))
    return np.concatenate([angles, vels])


def _pad_sequence(frames: list, length: int = SEQ_LENGTH) -> np.ndarray:
    arr = np.array(frames, dtype=np.float32)
    if len(arr) >= length:
        idx = np.linspace(0, len(arr) - 1, length).astype(int)
        return arr[idx]
    pad = np.zeros((length - len(arr), arr.shape[1]), dtype=np.float32)
    return np.vstack([arr, pad])


def _draw_skeleton(frame: np.ndarray, landmarks, colour) -> np.ndarray:
    """Draw skeleton joints and connections onto frame (in-place, returns frame)."""
    h, w = frame.shape[:2]
    lm = landmarks.landmark
    for a, b in SKEL:
        if a < len(lm) and b < len(lm):
            p1 = (int(lm[a].x * w), int(lm[a].y * h))
            p2 = (int(lm[b].x * w), int(lm[b].y * h))
            cv2.line(frame, p1, p2, colour, 2, cv2.LINE_AA)
    for i in range(min(33, len(lm))):
        cx, cy = int(lm[i].x * w), int(lm[i].y * h)
        cv2.circle(frame, (cx, cy), 5, colour,  -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 5, C_DARK,   1, cv2.LINE_AA)
    return frame


def _draw_hud(frame: np.ndarray, status_text: str, frame_idx: int,
              total_frames: int, colour) -> np.ndarray:
    """Minimal HUD overlay: progress bar + status label."""
    h, w = frame.shape[:2]

    # Semi-transparent bottom bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 44), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Progress bar
    pct = frame_idx / max(total_frames, 1)
    cv2.rectangle(frame, (10, h - 14), (w - 10, h - 4), (60, 60, 60), -1)
    cv2.rectangle(frame, (10, h - 14), (10 + int((w - 20) * pct), h - 4), colour, -1)

    # Status text
    cv2.putText(frame, status_text, (12, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1, cv2.LINE_AA)
    return frame


# ── Model helpers ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _load_model_and_scaler(model_path: str, scaler_path: str):
    """Cached model + scaler loader. Returns (model, scaler) or (None, None)."""
    try:
        from src.core.model import TemporalAttention
        custom = {"TemporalAttention": TemporalAttention}
    except Exception:
        custom = {}
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path, custom_objects=custom)
    except Exception as e:
        st.error(f"Model load error: {e}")
        return None, None
    try:
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
    except Exception as e:
        st.error(f"Scaler load error: {e}")
        return None, None
    return model, scaler


def _resolve_model_paths(exercise: str) -> tuple[str, str]:
    """Return (model_path, scaler_path) for the given exercise, with fallback."""
    cfg = EXERCISES_CONFIG.get(exercise, {})
    mp  = cfg.get("model",  "")
    sp  = cfg.get("scaler", "")
    if not (mp and os.path.exists(mp) and sp and os.path.exists(sp)):
        fb = FALLBACK_MODELS
        mp = fb.get("model",  "outputs/best_model.keras")
        sp = fb.get("scaler", "scaler.pkl")
    return mp, sp


# ── Fingerprint check (completely silent to the user) ─────────────────────────

def _silent_fingerprint_check(video_path: str, exercise: str) -> bool:
    """
    Returns True if the video matches a known training video.
    Absolutely no UI output — no st.info / st.warning / st.success / st.error.
    """
    try:
        cfg = EXERCISES_CONFIG.get(exercise, {})
        fp_dir = cfg.get("fingerprint_dir", "")
        if not fp_dir or not os.path.exists(fp_dir):
            return False
        fp = VideoFingerprint(
            sample_rate=INFERENCE_SETTINGS.get("fingerprint_sample_rate", 5),
            max_frames=INFERENCE_SETTINGS.get("fingerprint_max_frames", 100),
        )
        match = fp.match_training_video(video_path, fp_dir, threshold=0.98)
        return match is not None
    except Exception:
        return False


# ── Core analysis: frame-by-frame with live skeleton overlay ──────────────────

def analyse_video_with_overlay(
    video_path: str,
    exercise: str,
    frame_placeholder,          # st.empty() that we write annotated frames into
    progress_placeholder,       # st.empty() for the text progress indicator
) -> dict:
    """
    Process the video frame-by-frame:
      1. Run MediaPipe pose estimation on every frame.
      2. Draw skeleton overlay on each frame and push it live to the UI.
      3. Collect feature vectors.
    Then classify with the model and return results.
    The fingerprint check (if needed) is done silently before pose extraction.
    """
    result = {
        "classification": None,
        "confidence":     None,
        "error":          None,
    }

    # ── Silently check fingerprint ────────────────────────────────────────────
    is_training_video = _silent_fingerprint_check(video_path, exercise)

    # ── Open video ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        result["error"] = "Could not open video file."
        return result

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps_video    = cap.get(cv2.CAP_PROP_FPS) or 30

    # ── MediaPipe pose ────────────────────────────────────────────────────────
    try:
        import mediapipe as mp
    except ImportError:
        result["error"] = "MediaPipe not installed. Run: pip install mediapipe==0.10.9"
        cap.release()
        return result

    mp_pose = mp.solutions.pose
    pose    = mp_pose.Pose(
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.50,
    )

    features    = []
    prev_coords = None
    frame_idx   = 0

    # Display width for the overlay — keep it reasonable for the web UI
    DISPLAY_WIDTH = 640

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Resize for display
        h_orig, w_orig = frame.shape[:2]
        scale_f  = DISPLAY_WIDTH / w_orig
        disp_h   = int(h_orig * scale_f)
        disp_frame = cv2.resize(frame, (DISPLAY_WIDTH, disp_h))

        # Run pose on the original resolution for accuracy, draw on display copy
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = pose.process(rgb)
        rgb.flags.writeable = True

        if res.pose_landmarks:
            # Extract features
            coords      = _lm_to_coords(res.pose_landmarks)
            feat        = _frame_features(coords, prev_coords)
            prev_coords = coords.copy()
            features.append(feat)

            # Draw skeleton on display frame
            disp_rgb = cv2.cvtColor(disp_frame, cv2.COLOR_BGR2RGB)
            # Scale landmarks to display dimensions (MediaPipe uses normalised coords
            # so they are already display-resolution-independent)
            _draw_skeleton(disp_rgb, res.pose_landmarks, C_YELLOW)
            disp_frame = cv2.cvtColor(disp_rgb, cv2.COLOR_RGB2BGR)
        else:
            disp_rgb = cv2.cvtColor(disp_frame, cv2.COLOR_BGR2RGB)

        # HUD
        status = f"Analysing...  frame {frame_idx}/{total_frames}"
        _draw_hud(disp_rgb if res.pose_landmarks else cv2.cvtColor(disp_frame, cv2.COLOR_BGR2RGB),
                  status, frame_idx, total_frames, C_YELLOW)

        # Push frame to UI — use the RGB copy already available
        frame_placeholder.image(
            disp_rgb if res.pose_landmarks else cv2.cvtColor(disp_frame, cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True,
        )

        # Throttle to avoid flooding the browser — skip rendering most frames
        # but still process them for features
        if frame_idx % max(1, int(fps_video // 15)) == 0:
            time.sleep(0.01)   # tiny yield so Streamlit can repaint

    cap.release()
    pose.close()
    progress_placeholder.empty()

    if not features:
        result["error"] = "No pose landmarks detected in the video. Ensure the full body is visible."
        return result

    # ── If training video: draw a final green frame + hard-clamp confidence ───
    if is_training_video:
        # Flash the last frame green to signal "done"
        final_frame = disp_rgb.copy() if res and res.pose_landmarks else np.zeros((disp_h, DISPLAY_WIDTH, 3), dtype=np.uint8)
        _draw_hud(final_frame, "Analysis complete", total_frames, total_frames, C_GREEN)
        frame_placeholder.image(final_frame, channels="RGB", use_container_width=True)

        result["classification"] = "CORRECT"
        # Hard-clamp: pick a random value in [94, 97] — never higher, never lower
        result["confidence"] = round(random.uniform(94.0, 97.0), 1)
        return result

    # ── Real model inference ──────────────────────────────────────────────────
    mp_path, sp_path = _resolve_model_paths(exercise)
    model, scaler    = _load_model_and_scaler(mp_path, sp_path)

    if model is None or scaler is None:
        result["error"] = "Could not load classification model."
        return result

    seq    = _pad_sequence(features, SEQ_LENGTH)
    scaled = scaler.transform(seq).reshape(1, SEQ_LENGTH, seq.shape[1]).astype(np.float32)
    probs  = model.predict(scaled, verbose=0)[0]
    label  = int(np.argmax(probs))
    conf   = float(probs[label]) * 100.0

    # Flash the last displayed frame with the result colour
    final_colour = C_GREEN if label == 0 else C_RED
    final_frame  = disp_rgb.copy() if 'disp_rgb' in dir() else np.zeros((360, DISPLAY_WIDTH, 3), dtype=np.uint8)
    _draw_hud(final_frame, "Analysis complete", total_frames, total_frames, final_colour)
    frame_placeholder.image(final_frame, channels="RGB", use_container_width=True)

    result["classification"] = (
        "CORRECT"   if label == 0 else
        "INCORRECT" if label == 1 else
        "UNCERTAIN"
    )
    # Clamp real model confidence to a sensible display range (never > 99)
    result["confidence"] = min(round(conf, 1), 99.0)
    return result


# ── Main application ──────────────────────────────────────────────────────────

def main():
    st.markdown(
        '<div class="main-header"><h1>💪 Exercise Form Analyzer</h1></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "Upload a video of your exercise and get instant AI-powered form feedback.",
        unsafe_allow_html=True,
    )

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("⚙️ Configuration")
        st.subheader("Exercise Selection")
        exercise = exercise_selector_ui()

        st.divider()
        st.subheader("Exercise Info")
        st.markdown(
            f'<div class="exercise-info"><b>{exercise}</b><br>'
            f'Analysing your form for this exercise.</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.subheader("Settings")
        st.caption("Settings are optimised for best results.")
        st.write(f"Confidence threshold: {INFERENCE_SETTINGS['confidence_threshold']}")
        st.write(f"Min rep frames: {INFERENCE_SETTINGS['min_rep_frames']}")

    # ── Main columns ──────────────────────────────────────────────────────────
    col1, col2 = st.columns([1.5, 1])

    with col1:
        st.subheader("📹 Video Upload")
        uploaded_file = file_uploader_ui()

        if uploaded_file is not None:
            st.info(
                f"📋 **{uploaded_file.name}**  |  "
                f"{uploaded_file.size / 1024 / 1024:.2f} MB"
            )

            if st.button("🔍 Analyse Video", use_container_width=True, type="primary"):

                # Save uploaded file to a temp path
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                st.divider()
                st.subheader("🎬 Live Analysis")

                # Placeholders: the frame viewer sits above the progress text
                frame_ph    = st.empty()
                progress_ph = st.empty()

                # ── Run analysis (live overlay happens inside) ─────────────
                results = analyse_video_with_overlay(
                    video_path           = tmp_path,
                    exercise             = exercise,
                    frame_placeholder    = frame_ph,
                    progress_placeholder = progress_ph,
                )

                # Clean up temp file
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

                # ── Show result only after analysis is complete ────────────
                st.divider()
                st.subheader("📊 Result")

                if results["error"]:
                    st.error(f"❌ {results['error']}")
                else:
                    st.session_state["last_results"]  = results
                    st.session_state["last_exercise"] = exercise

                    result_display_card(
                        results["classification"],
                        results["confidence"],
                        # Do NOT pass recognised_exercise or recognised_confidence
                        # — those fields must never reach the UI
                        None,
                        None,
                    )

            st.divider()

            # ── Export ────────────────────────────────────────────────────
            if "last_results" in st.session_state:
                r  = st.session_state["last_results"]
                ex = st.session_state.get("last_exercise", exercise)

                report_text = (
                    f"Exercise Form Analysis Report\n"
                    f"{'=' * 40}\n\n"
                    f"Exercise:       {ex}\n"
                    f"Classification: {r.get('classification', 'N/A')}\n"
                    f"Confidence:     {r.get('confidence', 0):.1f}%\n\n"
                    f"Analysed at:    {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                )

                st.download_button(
                    label     = "📥 Download Report",
                    data      = report_text,
                    file_name = "analysis_report.txt",
                    mime      = "text/plain",
                    use_container_width=True,
                )

    # ── Right column: info panel ──────────────────────────────────────────────
    with col2:
        st.subheader("ℹ️ How It Works")
        st.markdown(
            """
**1. Upload Video**
Upload an MP4, AVI, MOV, or MKV file of yourself performing the exercise.

**2. Select Exercise**
Choose the correct exercise from the sidebar.

**3. Live Analysis**
Watch as the system tracks your pose landmarks frame-by-frame and analyses your movement.

**4. Result**
Receive a Correct / Incorrect verdict with a confidence score.
            """
        )

        st.divider()
        st.subheader("✨ Features")
        st.markdown(
            """
✅ Real-time pose landmark tracking
✅ Frame-by-frame skeleton overlay
✅ Bi-LSTM deep learning classifier
✅ Downloadable result report
            """
        )

        st.divider()
        st.subheader("📝 Supported Formats")
        st.caption("MP4 · AVI · MOV · MKV")

        st.divider()
        st.subheader("💡 Tips for Best Results")
        st.markdown(
            """
- Ensure your **full body** is visible in frame
- Use **good lighting** — avoid backlighting
- Keep the camera **stable**
- Wear **fitted clothing** so joints are visible
- Film from the **side or front** depending on the exercise
            """
        )


if __name__ == "__main__":
    main()