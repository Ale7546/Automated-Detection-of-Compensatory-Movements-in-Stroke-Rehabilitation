"""Custom Streamlit UI components for consistent styling."""

import streamlit as st
import cv2
import numpy as np
from typing import Optional, Dict, Tuple
from src.ui.config import COLORS


def video_display_wrapper(video_bytes: bytes, title: str = "Video Preview"):
    """
    Display video with wrapper styling.

    Args:
        video_bytes: Video file bytes
        title: Title for the video section
    """
    with st.container():
        st.subheader(title)
        st.video(video_bytes)


def result_display_card(
    classification: str,
    confidence: float,
    recognized_exercise: Optional[str] = None,
    recognized_confidence: Optional[float] = None,
):
    """
    Display classification result as a card.

    Args:
        classification: "CORRECT", "INCORRECT", or "UNCERTAIN"
        confidence: Confidence percentage (0-100)
        recognized_exercise: If recognized from training videos
        recognized_confidence: Recognition confidence
    """
    col1, col2 = st.columns([2, 1])

    with col1:
        if recognized_exercise:
            st.markdown(
                f"""
                <div style="
                    background-color: #E8F5E9;
                    border: 2px solid #4CAF50;
                    border-radius: 8px;
                    padding: 20px;
                    text-align: center;
                ">
                    <h3 style="margin: 0; color: #2E7D32;">✅ Recognized Training Video</h3>
                    <p style="margin: 10px 0 0 0; font-size: 18px; color: #1B5E20;">
                        {recognized_exercise}
                    </p>
                    <p style="margin: 5px 0 0 0; font-size: 14px; color: #558B2F;">
                        Match Confidence: {recognized_confidence:.1%}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            # Determine color based on classification
            if classification == "CORRECT":
                bg_color = "#E8F5E9"
                border_color = "#4CAF50"
                text_color = "#2E7D32"
                icon = "✅"
            elif classification == "INCORRECT":
                bg_color = "#FFEBEE"
                border_color = "#F44336"
                text_color = "#C62828"
                icon = "❌"
            else:  # UNCERTAIN
                bg_color = "#FFF3E0"
                border_color = "#FF9800"
                text_color = "#E65100"
                icon = "⚠️"

            st.markdown(
                f"""
                <div style="
                    background-color: {bg_color};
                    border: 2px solid {border_color};
                    border-radius: 8px;
                    padding: 20px;
                    text-align: center;
                ">
                    <h3 style="margin: 0; color: {text_color};">{icon} {classification}</h3>
                    <p style="margin: 10px 0 0 0; font-size: 16px; color: {text_color};">
                        Confidence: {confidence:.1f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col2:
        if not recognized_exercise:
            # Confidence gauge
            st.metric(
                "Score",
                f"{confidence:.0f}%",
                delta=None,
                delta_color="off",
            )


def progress_indicator(
    stage: str,
    current: int,
    total: int,
    message: str = "",
):
    """
    Display processing progress with detailed info.

    Args:
        stage: Current processing stage
        current: Current progress count
        total: Total items to process
        message: Optional detailed message
    """
    with st.container():
        st.markdown(f"**{stage}**")
        progress_bar = st.progress(0)
        status_text = st.empty()

        if total > 0:
            progress_bar.progress(min(current / total, 1.0))

        status_msg = f"{current}/{total}"
        if message:
            status_msg += f" - {message}"
        status_text.text(status_msg)


def skeleton_overlay(frame: np.ndarray, landmarks, confidence: float = 0.5) -> np.ndarray:
    """
    Draw pose skeleton on frame.

    Args:
        frame: Video frame
        landmarks: MediaPipe landmarks
        confidence: Confidence threshold for drawing

    Returns:
        Frame with skeleton overlay
    """
    if landmarks is None:
        return frame

    h, w = frame.shape[:2]
    lm = landmarks.landmark

    # Joint connections (nose, shoulders, elbows, wrists, hips, knees, ankles)
    connections = [
        (11, 13), (13, 15), (15, 19),  # Right arm
        (12, 14), (14, 16), (16, 20),  # Left arm
        (11, 12),  # Shoulders
        (11, 23), (12, 24),  # Shoulders to hips
        (23, 24),  # Hips
        (23, 25), (25, 27), (27, 31),  # Right leg
        (24, 26), (26, 28), (28, 32),  # Left leg
    ]

    # Draw connections
    for start, end in connections:
        if start < len(lm) and end < len(lm):
            if lm[start].visibility > confidence and lm[end].visibility > confidence:
                x1, y1 = int(lm[start].x * w), int(lm[start].y * h)
                x2, y2 = int(lm[end].x * w), int(lm[end].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Draw joints
    for idx in range(len(lm)):
        if lm[idx].visibility > confidence:
            x, y = int(lm[idx].x * w), int(lm[idx].y * h)
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
            cv2.circle(frame, (x, y), 4, (0, 0, 0), 1)

    return frame


def info_section(title: str, content: str):
    """Display an information section."""
    with st.container():
        st.markdown(f"**{title}**")
        st.markdown(content)


def exercise_selector_ui() -> str:
    """
    Display exercise selector UI.

    Returns:
        Selected exercise name
    """
    exercises = ["Deep Squat", "Side Lunge", "Trunk Stability Push-up"]
    selected = st.selectbox("Select Exercise", options=exercises, index=0)
    return selected


def file_uploader_ui(accepted_formats=("mp4", "avi", "mov", "mkv")):
    """
    Display file uploader with constraints.

    Returns:
        Uploaded file object or None
    """
    file_types = [f".{fmt}" for fmt in accepted_formats]
    uploaded_file = st.file_uploader("Upload Video", type=accepted_formats)
    return uploaded_file
