"""
preprocess.py
Phase 2 preprocessing for TRSP Dataset → ST-GCN-ready tensors.

ACTUAL CSV FORMAT (verified from raw data):
  Joint_Positions.csv : shape (num_frames * 25, 3)
    - Each row = one joint: [X, Y, Z]
    - 25 consecutive rows = one frame
    - Reshape: data.reshape(num_frames, 25, 3)
  Labels.csv : shape (num_frames, 1)
    - Per-frame label: 1=Correct, 2=ShoulderElev, 3=TrunkRotation, 4=TrunkLean

PATIENT NOTES:
  - Stroke patients (P01-P09) may exhibit real compensations within "correct" exercises
  - Some patients have multiple sessions: e.g. Rch_Sd2Sd_Bck_L_1, _2
    The _N suffix is stripped to map to canonical COMP_LABELS
  - All 19 subjects are included in the dataset

Outputs (to data/processed/):
  X.npy        — shape (N, T, V, C) = (N, 64, 25, 6)
  y.npy        — shape (N,)          — 0-indexed labels (0-3)
  subjects.npy — shape (N,)          — subject ID strings for LOSO
  metadata.npz — summary statistics

Where:
  N = number of windows (samples)
  T = WINDOW_SIZE frames
  V = 25 joints
  C = 6 features (3 joint coords + 3 bone vectors)
"""

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path so we can import utils
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import (
    WINDOW_SIZE, STRIDE, NUM_JOINTS, RAW_TO_CLASS, CLASS_NAMES, COMP_LABELS,
    strip_exercise_suffix,
    normalize_skeleton, compute_bone_features,
    sliding_window_seq, sliding_window_labels,
)

# ── CONFIG ────────────────────────────────────────────────────────────────────

WORKSPACE = os.environ.get("TRSP_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT  = os.path.join(WORKSPACE, "archive", "data_new")
OUTPUT_DIR = os.path.join(WORKSPACE, "data", "processed")


# ── I/O HELPERS ───────────────────────────────────────────────────────────────

def load_recording(jp_path: str) -> np.ndarray:
    """
    Load Joint_Positions.csv and reshape to (T, V, 3).

    The CSV has shape (T*25, 3): each row is one joint [X,Y,Z],
    and 25 consecutive rows form one frame.

    Returns:
        np.ndarray of shape (T, 25, 3) as float32
    """
    data = pd.read_csv(jp_path, header=None).values.astype(np.float32)
    total_rows, cols = data.shape

    if cols != 3:
        raise ValueError(f"Expected 3 columns in Joint_Positions.csv, got {cols}: {jp_path}")
    if total_rows % NUM_JOINTS != 0:
        raise ValueError(
            f"Row count {total_rows} not divisible by NUM_JOINTS={NUM_JOINTS}: {jp_path}"
        )

    num_frames = total_rows // NUM_JOINTS
    return data.reshape(num_frames, NUM_JOINTS, 3)


def load_labels(lb_path: str) -> np.ndarray:
    """
    Load Labels.csv and convert raw labels (1-4) to 0-indexed classes (0-3).

    Returns:
        np.ndarray of shape (T,) as int32
    """
    raw = pd.read_csv(lb_path, header=None).iloc[:, 0].values.astype(int)
    # Map raw labels 1→0, 2→1, 3→2, 4→3
    mapped = np.array([RAW_TO_CLASS[v] for v in raw], dtype=np.int32)
    return mapped


# ── MAIN PREPROCESSING ────────────────────────────────────────────────────────

def preprocess_dataset(
    data_root: str = DATA_ROOT,
    output_dir: str = OUTPUT_DIR,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
    verbose: bool = True,
) -> tuple:
    """
    Preprocess the TRSP dataset into fixed-length windows for ST-GCN training.

    Steps per recording:
      1. Load Joint_Positions.csv → (T, 25, 3)
      2. Load Labels.csv → (T,) frame-level classes
      3. Normalize: center skeleton on SpineBase at each frame
      4. Compute bone vectors: each joint relative to its parent
      5. Concatenate joint + bone → (T, 25, 6)
      6. Sliding window segmentation → windows of shape (W, 25, 6)
      7. Assign window label via majority vote over frame labels

    Returns:
        X         — np.ndarray (N, T, V, C)
        y         — np.ndarray (N,)
        subjects  — np.ndarray (N,) of subject ID strings
    """
    os.makedirs(output_dir, exist_ok=True)

    all_windows   = []
    all_labels    = []
    all_subjects  = []
    all_exercises = []
    skipped       = []


    subjects = sorted(os.listdir(data_root))

    for subject in tqdm(subjects, desc="Subjects", disable=not verbose):
        subject_path = os.path.join(data_root, subject)
        if not os.path.isdir(subject_path):
            continue

        exercises = sorted(os.listdir(subject_path))

        for exercise in exercises:
            exercise_path = os.path.join(subject_path, exercise)
            jp_path       = os.path.join(exercise_path, "Joint_Positions.csv")
            lb_path       = os.path.join(exercise_path, "Labels.csv")

            if not (os.path.exists(jp_path) and os.path.exists(lb_path)):
                continue

            # Strip _1/_2 suffixes before looking up label
            canonical_exercise = strip_exercise_suffix(exercise)

            if canonical_exercise not in COMP_LABELS:
                skipped.append(f"{subject}/{exercise}")
                if verbose:
                    print(f"  [SKIP] Unknown exercise: {subject}/{exercise}")
                continue

            # ── 1. Load raw data ────────────────────────────────────────────
            try:
                seq = load_recording(jp_path)       # (T, 25, 3)
                frame_labels = load_labels(lb_path)  # (T,)
            except (ValueError, KeyError) as e:
                skipped.append(f"{subject}/{exercise} — {e}")
                if verbose:
                    print(f"  [ERROR] {subject}/{exercise}: {e}")
                continue

            # Verify frame count matches
            T_seq = seq.shape[0]
            T_lbl = len(frame_labels)
            if T_seq != T_lbl:
                msg = f"Frame mismatch: JP={T_seq}, Labels={T_lbl}"
                skipped.append(f"{subject}/{exercise} — {msg}")
                if verbose:
                    print(f"  [ERROR] {subject}/{exercise}: {msg}")
                continue

            # ── 2. Normalize skeleton (center on SpineBase) ─────────────────
            seq = normalize_skeleton(seq)

            # ── 3. Compute bone vectors ─────────────────────────────────────
            bones = compute_bone_features(seq)

            # ── 4. Concatenate: positions + bones → (T, 25, 6) ─────────────
            seq_combined = np.concatenate([seq, bones], axis=-1)

            # ── 5. Sliding window on both seq and labels ────────────────────
            seq_windows   = sliding_window_seq(seq_combined, window_size, stride)
            label_windows = sliding_window_labels(frame_labels, window_size, stride)

            assert len(seq_windows) == len(label_windows), (
                f"Window count mismatch: seq={len(seq_windows)}, labels={len(label_windows)}"
            )

            # Map exercise name to user-friendly string
            if 'Fwr_Bck_L' in canonical_exercise:
                ex_name = 'Forward Reaching & Return (Left Arm)'
            elif 'Fwr_Bck_R' in canonical_exercise:
                ex_name = 'Forward Reaching & Return (Right Arm)'
            elif 'Sd2Sd_Bck_L' in canonical_exercise:
                ex_name = 'Side-to-Side Reaching & Return (Left Arm)'
            elif 'Sd2Sd_Bck_R' in canonical_exercise:
                ex_name = 'Side-to-Side Reaching & Return (Right Arm)'
            else:
                ex_name = 'Upper Limb Reaching Exercise'

            for w, lbl in zip(seq_windows, label_windows):
                all_windows.append(w)
                all_labels.append(lbl)
                all_subjects.append(subject)
                all_exercises.append(ex_name)

    if not all_windows:
        raise RuntimeError("No windows were generated. Check DATA_ROOT path and CSV format.")

    # ── Stack into arrays ───────────────────────────────────────────────────
    X        = np.stack(all_windows, axis=0).astype(np.float32)  # (N, T, V, C)
    y        = np.array(all_labels, dtype=np.int32)               # (N,)
    subjects = np.array(all_subjects)                             # (N,)
    exercises_arr = np.array(all_exercises)

    # ── Report ──────────────────────────────────────────────────────────────
    if verbose:
        unique_cls, counts = np.unique(y, return_counts=True)
        print(f"\n{'='*55}")
        print(f"  Preprocessing Complete")
        print(f"{'='*55}")
        print(f"  X shape      : {X.shape}  -> (samples, frames, joints, features)")
        print(f"  y shape      : {y.shape}")
        print(f"  Subjects     : {sorted(set(subjects.tolist()))}")
        print(f"  Exercises    : {sorted(set(exercises_arr.tolist()))}")
        print(f"  Class dist.  :")
        for cls, cnt in zip(unique_cls, counts):
            print(f"    {cls} ({CLASS_NAMES[cls]:>13}): {cnt:>5} windows")
        print(f"  Value range  : [{X.min():.4f}, {X.max():.4f}]")
        print(f"  NaN count    : {np.isnan(X).sum()}")
        if skipped:
            print(f"  Skipped ({len(skipped)}): {skipped}")
        print(f"{'='*55}")

    # ── Save ────────────────────────────────────────────────────────────────
    np.save(os.path.join(output_dir, "X.npy"),        X)
    np.save(os.path.join(output_dir, "y.npy"),        y)
    np.save(os.path.join(output_dir, "subjects.npy"), subjects)
    np.save(os.path.join(output_dir, "exercises.npy"), exercises_arr)


    # Save metadata for quick reference
    np.savez(
        os.path.join(output_dir, "metadata.npz"),
        num_samples   = np.array(len(y)),
        window_size   = np.array(window_size),
        stride        = np.array(stride),
        num_joints    = np.array(NUM_JOINTS),
        num_features  = np.array(6),
        class_names   = np.array([CLASS_NAMES[i] for i in range(4)]),
        unique_subjects = np.unique(subjects),
    )

    if verbose:
        print(f"\n  Saved to: {output_dir}")

    return X, y, subjects


# ── SANITY CHECK ──────────────────────────────────────────────────────────────

def sanity_check(output_dir: str = OUTPUT_DIR):
    """Quick validation of saved preprocessing outputs."""
    print("\n=== SANITY CHECK ===")

    X = np.load(os.path.join(output_dir, "X.npy"))
    y = np.load(os.path.join(output_dir, "y.npy"))
    s = np.load(os.path.join(output_dir, "subjects.npy"))

    unique_cls, counts = np.unique(y, return_counts=True)

    print(f"X shape     : {X.shape}")
    print(f"y shape     : {y.shape}")
    print(f"Subjects    : {sorted(set(s.tolist()))}")
    print(f"Class counts: { {CLASS_NAMES[c]: int(n) for c, n in zip(unique_cls, counts)} }")
    print(f"Value range : min={X.min():.4f}, max={X.max():.4f}")
    print(f"NaN check   : {np.isnan(X).sum()} NaNs (must be 0)")

    assert np.isnan(X).sum() == 0, "NaN values found in X!"
    assert X.shape[1] == WINDOW_SIZE, f"Expected T={WINDOW_SIZE}, got {X.shape[1]}"
    assert X.shape[2] == NUM_JOINTS,  f"Expected V={NUM_JOINTS}, got {X.shape[2]}"
    assert X.shape[3] == 6,           f"Expected C=6, got {X.shape[3]}"
    assert set(y.tolist()).issubset({0, 1, 2, 3}), f"Unexpected label values: {set(y.tolist())}"

    print("\n  All checks passed!")


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    X, y, subjects = preprocess_dataset()
    sanity_check()
