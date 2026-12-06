"""
preprocess_9d.py  --  Phase 4: 9-D node feature preprocessing
Extends 6-D pipeline by adding per-joint velocity as the 3rd stream.

New node features per joint per frame (C=9):
    [X, Y, Z]           -- position (normalized to SpineBase)
    [bX, bY, bZ]        -- bone vector (joint - parent)
    [vX, vY, vZ]        -- velocity  (pos[t] - pos[t-1], frame 0 = zeros)

Output:
    data/processed/X_9d.npy     -- shape (N, T, V, 9)
    data/processed/y.npy        -- shared with 6D (labels don't change)
    data/processed/subjects.npy -- shared with 6D

Usage:
    python src/preprocess_9d.py
"""

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import (
    WINDOW_SIZE, STRIDE, NUM_JOINTS,
    RAW_TO_CLASS, CLASS_NAMES, COMP_LABELS,
    strip_exercise_suffix,
    normalize_skeleton, compute_bone_features, compute_velocity,
    sliding_window_seq, sliding_window_labels,
)

WORKSPACE = os.environ.get("TRSP_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT  = os.path.join(WORKSPACE, "archive", "data_new")
OUTPUT_DIR = os.path.join(WORKSPACE, "data", "processed")


def load_recording(jp_path):
    data = pd.read_csv(jp_path, header=None).values.astype(np.float32)
    total_rows, cols = data.shape
    if cols != 3:
        raise ValueError(f"Expected 3 columns, got {cols}: {jp_path}")
    if total_rows % NUM_JOINTS != 0:
        raise ValueError(f"Rows {total_rows} not divisible by {NUM_JOINTS}: {jp_path}")
    return data.reshape(total_rows // NUM_JOINTS, NUM_JOINTS, 3)


def load_labels(lb_path):
    raw = pd.read_csv(lb_path, header=None).iloc[:, 0].values.astype(int)
    return np.array([RAW_TO_CLASS[v] for v in raw], dtype=np.int32)


def preprocess_9d():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_windows, all_labels, all_subjects = [], [], []
    skipped = []

    subjects = sorted(os.listdir(DATA_ROOT))

    for subject in tqdm(subjects, desc="Subjects"):
        subject_path = os.path.join(DATA_ROOT, subject)
        if not os.path.isdir(subject_path):
            continue

        for exercise in sorted(os.listdir(subject_path)):
            exercise_path = os.path.join(subject_path, exercise)
            jp_path = os.path.join(exercise_path, "Joint_Positions.csv")
            lb_path = os.path.join(exercise_path, "Labels.csv")

            if not (os.path.exists(jp_path) and os.path.exists(lb_path)):
                continue

            canonical = strip_exercise_suffix(exercise)
            if canonical not in COMP_LABELS:
                skipped.append(f"{subject}/{exercise}")
                continue

            try:
                seq = load_recording(jp_path)       # (T, 25, 3)
                frame_labels = load_labels(lb_path)  # (T,)
            except (ValueError, KeyError) as e:
                skipped.append(f"{subject}/{exercise} -- {e}")
                continue

            if seq.shape[0] != len(frame_labels):
                skipped.append(f"{subject}/{exercise} -- frame mismatch")
                continue

            # ── Feature engineering ────────────────────────────────────────
            seq_norm = normalize_skeleton(seq)          # (T, V, 3)
            bones    = compute_bone_features(seq_norm)  # (T, V, 3)
            vel      = compute_velocity(seq_norm)       # (T, V, 3)

            # Concatenate all 3 streams → (T, V, 9)
            seq_9d = np.concatenate([seq_norm, bones, vel], axis=-1)

            # ── Sliding window ─────────────────────────────────────────────
            seq_windows   = sliding_window_seq(seq_9d, WINDOW_SIZE, STRIDE)
            label_windows = sliding_window_labels(frame_labels, WINDOW_SIZE, STRIDE)

            if len(seq_windows) != len(label_windows):
                skipped.append(f"{subject}/{exercise} -- window mismatch")
                continue

            for w, lbl in zip(seq_windows, label_windows):
                all_windows.append(w)
                all_labels.append(lbl)
                all_subjects.append(subject)

    if not all_windows:
        raise RuntimeError("No windows generated. Check DATA_ROOT.")

    X        = np.stack(all_windows, axis=0).astype(np.float32)
    y        = np.array(all_labels, dtype=np.int32)
    subjects = np.array(all_subjects)

    # ── Report ─────────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  9D Preprocessing Complete")
    print(f"{'='*55}")
    print(f"  X shape : {X.shape}  -> (N, T=64, V=25, C=9)")
    print(f"  y shape : {y.shape}")
    unique_cls, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique_cls, counts):
        print(f"    Class {cls} ({CLASS_NAMES[cls]:>13}): {cnt:>5} windows")
    print(f"  Value range  : [{X.min():.4f}, {X.max():.4f}]")
    print(f"  NaN count    : {np.isnan(X).sum()} (must be 0)")
    if skipped:
        print(f"  Skipped ({len(skipped)}): {skipped[:5]}...")
    print(f"{'='*55}")

    assert np.isnan(X).sum() == 0, "NaN values found!"
    assert X.shape[2] == 25
    assert X.shape[3] == 9

    # ── Save ───────────────────────────────────────────────────────────────
    np.save(os.path.join(OUTPUT_DIR, "X_9d.npy"),      X)
    np.save(os.path.join(OUTPUT_DIR, "y.npy"),         y)      # same as before
    np.save(os.path.join(OUTPUT_DIR, "subjects.npy"),  subjects)
    print(f"\n  Saved X_9d.npy to: {OUTPUT_DIR}")

    return X, y, subjects


if __name__ == "__main__":
    preprocess_9d()
