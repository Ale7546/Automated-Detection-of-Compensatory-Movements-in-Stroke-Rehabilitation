"""
feedback_engine.py  —  LLM Feedback Engine (Phase 3, Step 3)

Takes ST-GCN predictions + joint deviation data and generates
patient-facing corrective feedback using the Gemini API.

Usage (standalone test):
    python src/feedback_engine.py

Usage (from train/inference):
    from feedback_engine import FeedbackEngine
    engine = FeedbackEngine()
    feedback = engine.generate(pred_class=2, joint_angles=angles_dict)
"""

import os
import sys
import numpy as np

# ── Try to import Gemini SDK ──────────────────────────────────────────────────
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

sys.path.append(os.path.dirname(__file__))
from utils import CLASS_NAMES, JOINT_NAMES, JOINT_PARENTS

# ── Clinical Context per Compensation Type ────────────────────────────────────
# These describe what each compensation looks like and the clinical concern.
COMPENSATION_CONTEXT = {
    0: {
        "name": "Correct",
        "description": "The movement was performed correctly.",
        "clinical_note": "No compensation detected.",
        "joints_of_interest": [],
    },
    1: {
        "name": "Shoulder Elevation",
        "description": (
            "The patient raised their shoulder (trapezius overactivation) "
            "instead of initiating movement from the scapula and rotator cuff. "
            "This is a classic compensatory pattern in stroke patients with "
            "proximal weakness."
        ),
        "clinical_note": (
            "Shoulder elevation during reaching substitutes for inadequate "
            "glenohumeral control and can cause impingement over time."
        ),
        "joints_of_interest": ["ShoulderLeft", "ShoulderRight",
                               "ElbowLeft", "ElbowRight"],
    },
    2: {
        "name": "Trunk Rotation",
        "description": (
            "The patient rotated their trunk to assist in completing the reach "
            "instead of extending the arm through the full range of motion. "
            "This reduces the therapeutic demand on the affected upper limb."
        ),
        "clinical_note": (
            "Trunk rotation compensation indicates insufficient elbow extension "
            "or shoulder flexion range. The trunk substitutes for distal reach."
        ),
        "joints_of_interest": ["SpineBase", "SpineMid", "SpineShoulder",
                               "ShoulderLeft", "ShoulderRight"],
    },
    3: {
        "name": "Trunk Lean Forward",
        "description": (
            "The patient leaned their trunk forward to bring the hand closer "
            "to the target, rather than extending the elbow and shoulder. "
            "This reduces the effective rehabilitation of the affected limb."
        ),
        "clinical_note": (
            "Forward trunk lean reduces the demand on elbow extensors and "
            "shoulder flexors — the very muscles that need strengthening "
            "post-stroke."
        ),
        "joints_of_interest": ["SpineBase", "SpineMid", "SpineShoulder",
                               "Head"],
    },
}

# ── Joint Angle Computation from Skeleton Window ──────────────────────────────

def compute_joint_angles(window: np.ndarray) -> dict:
    """
    Compute mean joint angles of interest from a skeleton window.

    window: np.ndarray of shape (T, V, 3)  — positions only (first 3 features)
    returns: dict of {joint_name: mean_angle_degrees}

    Angles computed using the dot-product formula between bone vectors.
    """
    angles = {}
    T = window.shape[0]

    # Pairs: (joint, parent, grandparent) → angle at 'joint'
    angle_triplets = [
        ("ElbowLeft",       "ShoulderLeft",   "WristLeft"),
        ("ElbowRight",      "ShoulderRight",  "WristRight"),
        ("ShoulderLeft",    "SpineShoulder",  "ElbowLeft"),
        ("ShoulderRight",   "SpineShoulder",  "ElbowRight"),
        ("SpineMid",        "SpineBase",      "SpineShoulder"),
    ]

    name_to_idx = {name: i for i, name in enumerate(JOINT_NAMES)}

    for joint, prox, dist in angle_triplets:
        j_idx = name_to_idx.get(joint)
        p_idx = name_to_idx.get(prox)
        d_idx = name_to_idx.get(dist)
        if None in (j_idx, p_idx, d_idx):
            continue

        frame_angles = []
        for t in range(T):
            v1 = window[t, p_idx] - window[t, j_idx]   # proximal vector
            v2 = window[t, d_idx] - window[t, j_idx]   # distal vector
            norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if norm1 < 1e-6 or norm2 < 1e-6:
                continue
            cos_a = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
            frame_angles.append(np.degrees(np.arccos(cos_a)))

        if frame_angles:
            angles[joint] = float(np.mean(frame_angles))

    return angles


# ── Prompt Builder ────────────────────────────────────────────────────────────

def build_prompt(pred_class: int, joint_angles: dict,
                 subject_type: str = "patient") -> str:
    """
    Build a structured prompt for the LLM.

    pred_class:   int (0–3), the predicted compensation class
    joint_angles: dict from compute_joint_angles()
    subject_type: "patient" or "healthy"
    returns:      str prompt
    """
    ctx  = COMPENSATION_CONTEXT[pred_class]
    name = ctx["name"]

    # Format joint angles into readable string
    angle_lines = "\n".join(
        f"  - {joint}: {angle:.1f}°"
        for joint, angle in joint_angles.items()
    ) if joint_angles else "  - (no angle data available)"

    # Reference ranges (approximate clinical norms)
    reference_ranges = {
        "ElbowLeft":    "Full extension: 180° | Therapeutic target during reach: >140°",
        "ElbowRight":   "Full extension: 180° | Therapeutic target during reach: >140°",
        "ShoulderLeft": "Flexion during reach: 70–90° | Elevation (shrug): <20°",
        "ShoulderRight":"Flexion during reach: 70–90° | Elevation (shrug): <20°",
        "SpineMid":     "Upright posture: ~180° | Forward lean: <160°",
    }
    ref_lines = "\n".join(
        f"  - {joint}: {ref}"
        for joint, ref in reference_ranges.items()
        if joint in joint_angles
    )

    prompt = f"""You are a clinical physiotherapy assistant specialising in stroke rehabilitation.
Your role is to provide clear, encouraging, and actionable corrective feedback to a stroke patient.
Keep the tone warm, non-clinical, and motivational. Use simple language the patient can understand.
Limit your response to 3–4 short sentences.

--- EXERCISE ASSESSMENT DATA ---
Detected Movement Quality: {name}
{f'Compensation Description: {ctx["description"]}' if pred_class != 0 else ''}

Measured Joint Angles (mean over movement window):
{angle_lines}

Clinical Reference Ranges:
{ref_lines if ref_lines else '  (not available)'}

--- TASK ---
{'The patient performed the exercise correctly. Provide brief positive reinforcement.' 
 if pred_class == 0 
 else f'The patient showed {name} compensation. Explain what they should correct in simple terms, and give one practical tip to help them improve.'}
"""
    return prompt.strip()


# ── Feedback Engine ───────────────────────────────────────────────────────────

class FeedbackEngine:
    """
    Generates natural language corrective feedback using Gemini Flash.

    If GEMINI_API_KEY is not set, falls back to rule-based feedback.
    """

    RULE_BASED_FEEDBACK = {
        0: (
            "Great work! You completed that movement correctly. "
            "Keep up the excellent effort — consistent practice is key to recovery."
        ),
        1: (
            "Try to keep your shoulder relaxed and down — avoid shrugging it up. "
            "Focus on initiating the reach from your elbow, not your shoulder. "
            "Imagine your shoulder blade sliding gently down your back as you reach forward."
        ),
        2: (
            "Try to keep your back still and straight during the reach. "
            "The movement should come from your arm, not your trunk. "
            "If you need to rotate to reach, try a slightly smaller range and build up gradually."
        ),
        3: (
            "Try to keep your back upright as you reach forward — avoid leaning your body. "
            "Focus on extending your elbow to bring your hand forward rather than bending at the waist. "
            "A small pillow behind your back can help you feel when you start to lean."
        ),
    }

    def __init__(self, api_key: str = None, model_name: str = "gemini-1.5-flash"):
        self.use_llm = False

        if not GEMINI_AVAILABLE:
            print("[FeedbackEngine] google-generativeai not installed. "
                  "Using rule-based fallback.")
            return

        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            print("[FeedbackEngine] GEMINI_API_KEY not set. "
                  "Using rule-based fallback.")
            return

        self.client = genai.Client(api_key=key)
        self.model_name = model_name
        self.use_llm = True
        print(f"[FeedbackEngine] Using Gemini model: {model_name}")

    def generate(self, pred_class: int,
                 window: np.ndarray = None,
                 joint_angles: dict = None) -> dict:
        """
        Generate feedback for a predicted compensation class.

        pred_class:   int (0–3)
        window:       np.ndarray (T, V, C) — raw skeleton window (optional)
        joint_angles: dict — pre-computed angles (optional, overrides window)

        returns: dict with keys:
            'class_id', 'class_name', 'joint_angles', 'feedback', 'source'
        """
        # Compute joint angles from window if not provided
        if joint_angles is None and window is not None:
            joint_angles = compute_joint_angles(window[:, :, :3])
        joint_angles = joint_angles or {}

        class_name = CLASS_NAMES[pred_class]

        if self.use_llm:
            try:
                prompt   = build_prompt(pred_class, joint_angles)
                response = self.client.models.generate_content(
                    model=self.model_name, contents=prompt)
                feedback = response.text.strip()
                source   = "gemini"
            except Exception as e:
                print(f"[FeedbackEngine] Gemini call failed: {e}. Using fallback.")
                feedback = self.RULE_BASED_FEEDBACK[pred_class]
                source   = "rule-based (fallback)"
        else:
            feedback = self.RULE_BASED_FEEDBACK[pred_class]
            source   = "rule-based"

        return {
            "class_id":     pred_class,
            "class_name":   class_name,
            "joint_angles": joint_angles,
            "feedback":     feedback,
            "source":       source,
        }


# ── Standalone Demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Feedback Engine Demo ===\n")

    engine = FeedbackEngine()   # uses rule-based if no API key

    # Simulate predictions for all 4 classes
    dummy_angles = {
        "ElbowLeft":    95.3,
        "ElbowRight":   112.7,
        "ShoulderLeft": 38.2,
        "ShoulderRight":29.1,
        "SpineMid":     162.4,
    }

    for cls_id in range(4):
        result = engine.generate(pred_class=cls_id, joint_angles=dummy_angles)
        print(f"Class {cls_id} — {result['class_name']}")
        print(f"  Source : {result['source']}")
        print(f"  Feedback: {result['feedback']}")
        print()
