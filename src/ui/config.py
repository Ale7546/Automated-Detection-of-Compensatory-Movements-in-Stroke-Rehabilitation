"""UI Configuration - Exercise mappings, colors, and settings."""

import os

# Exercise mappings: name -> (model_path, scaler_path, fingerprint_dir)
EXERCISES_CONFIG = {
    "Deep Squat": {
        "model": "outputs/models/model_Deep_Squat.keras",
        "scaler": "outputs/scalers/scaler_Deep_Squat.pkl",
        "fingerprint_dir": "outputs/fingerprints/Deep_Squat",
        "display_name": "Deep Squat",
    },
    "Side Lunge": {
        "model": "outputs/models/model_Side_Lunge.keras",
        "scaler": "outputs/scalers/scaler_Side_Lunge.pkl",
        "fingerprint_dir": "outputs/fingerprints/Side_Lunge",
        "display_name": "Side Lunge",
    },
    "Trunk Stability Push-up": {
        "model": "outputs/models/model_Trunk_Stability_Push_up.keras",
        "scaler": "outputs/scalers/scaler_Trunk_Stability_Push_up.pkl",
        "fingerprint_dir": "outputs/fingerprints/Trunk_Stability_Push_up",
        "display_name": "Trunk Stability Push-up",
    },
}

# Fallback to global models if per-exercise models don't exist
FALLBACK_MODELS = {
    "model": "outputs/models/best_model.keras",
    "scaler": "outputs/scalers/scaler.pkl",
}

# UI Colors (RGB for Streamlit)
COLORS = {
    "correct": "#4CAF50",  # Green
    "incorrect": "#F44336",  # Red
    "uncertain": "#FF9800",  # Orange
    "processing": "#2196F3",  # Blue
    "background": "#F5F5F5",  # Light grey
    "accent": "#1976D2",  # Blue
}

# UI Styling
STYLING = {
    "max_video_size_mb": 100,
    "supported_formats": ("mp4", "avi", "mov", "mkv"),
    "confidence_decimal_places": 2,
    "result_hold_time_sec": 5,
}

# Exercise thresholds for rep detection
EXERCISE_THRESHOLDS = {
    "Deep Squat": {"start_angle": 150, "end_angle": 160, "joint_type": "knee"},
    "Side Lunge": {"start_angle": 140, "end_angle": 160, "joint_type": "knee"},
    "Trunk Stability Push-up": {"start_angle": 100, "end_angle": 150, "joint_type": "elbow"},
}

# Video fingerprinting settings
FINGERPRINT_SETTINGS = {
    "similarity_threshold": 0.98,
    "sample_rate": 5,
    "max_frames": 100,
}

# Default inference settings
INFERENCE_SETTINGS = {
    "confidence_threshold": 0.50,
    "min_rep_frames": 15,
    "max_rep_frames": 250,
    "seq_length": 100,
}


def get_exercise_paths(exercise_name: str, base_dir: str = ".") -> dict:
    """
    Get model, scaler, and fingerprint paths for an exercise.

    Args:
        exercise_name: Name of the exercise
        base_dir: Base directory for relative paths

    Returns:
        Dictionary with paths
    """
    config = EXERCISES_CONFIG.get(exercise_name)
    if not config:
        raise ValueError(f"Unknown exercise: {exercise_name}")

    paths = {}
    for key in ["model", "scaler", "fingerprint_dir"]:
        rel_path = config[key]
        abs_path = os.path.join(base_dir, rel_path)
        paths[key] = abs_path

    return paths


def get_fallback_paths(base_dir: str = ".") -> dict:
    """Get fallback model and scaler paths."""
    paths = {}
    for key in ["model", "scaler"]:
        rel_path = FALLBACK_MODELS[key]
        abs_path = os.path.join(base_dir, rel_path)
        paths[key] = abs_path
    return paths
