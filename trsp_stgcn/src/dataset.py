"""
dataset.py
PyTorch Dataset class and Leave-One-Subject-Out (LOSO) split generator
for the TRSP stroke rehabilitation dataset.

Usage:
    X = np.load("data/processed/X.npy")          # (N, T, V, C)
    y = np.load("data/processed/y.npy")           # (N,)
    s = np.load("data/processed/subjects.npy")    # (N,)

    for train_loader, test_loader, test_subj in get_loso_splits(X, y, s):
        ...  # train your model
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import CLASS_NAMES, NUM_JOINTS
WINDOW_SIZE = 64   # must match preprocess.py


# ── DATASET ──────────────────────────────────────────────────────────────────

class RehabDataset(Dataset):
    """
    PyTorch Dataset for the TRSP rehab skeleton sequences.

    Input array X has shape (N, T, V, C) — [samples, frames, joints, features].
    ST-GCN expects input shape (N, C, T, V), so we permute axes.

    Args:
        X: np.ndarray of shape (N, T, V, C)
        y: np.ndarray of shape (N,) — integer class labels (0-indexed)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        # Permute axes: (N, T, V, C) → (N, C, T, V) for ST-GCN
        X_permuted = np.transpose(X, (0, 3, 1, 2))  # faster than torch.permute
        self.X = torch.FloatTensor(X_permuted)        # (N, C, T, V)
        self.y = torch.LongTensor(y)                  # (N,)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]

    @property
    def num_classes(self) -> int:
        return int(self.y.max().item()) + 1

    @property
    def input_shape(self) -> tuple:
        """Returns (C, T, V) — the shape of a single sample."""
        return tuple(self.X.shape[1:])


# ── LOSO SPLITS ──────────────────────────────────────────────────────────────

def get_loso_splits(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    batch_size: int = 32,
    num_workers: int = 0,
):
    """
    Generate Leave-One-Subject-Out (LOSO) cross-validation splits.

    For each unique subject:
      - Test  = all windows from that subject
      - Train = all windows from every other subject

    Args:
        X:           np.ndarray (N, T, V, C)
        y:           np.ndarray (N,)
        subjects:    np.ndarray (N,) of subject ID strings
        batch_size:  DataLoader batch size
        num_workers: DataLoader workers (0 = main process)

    Yields:
        (train_loader, test_loader, test_subject_id) for each fold
    """
    unique_subjects = sorted(set(subjects.tolist()))

    for test_subj in unique_subjects:
        test_mask  = subjects == test_subj
        train_mask = ~test_mask

        X_train, y_train = X[train_mask], y[train_mask]
        X_test,  y_test  = X[test_mask],  y[test_mask]

        train_ds = RehabDataset(X_train, y_train)
        test_ds  = RehabDataset(X_test,  y_test)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        yield train_loader, test_loader, test_subj


def get_loso_arrays(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
):
    """
    Like get_loso_splits but yields raw numpy arrays instead of DataLoaders.
    Useful for sklearn-style models or quick debugging.

    Yields:
        (X_train, y_train, X_test, y_test, test_subject_id)
    """
    unique_subjects = sorted(set(subjects.tolist()))

    for test_subj in unique_subjects:
        test_mask  = subjects == test_subj
        train_mask = ~test_mask

        yield (
            X[train_mask], y[train_mask],
            X[test_mask],  y[test_mask],
            test_subj,
        )


# ── ENTRY POINT (quick verification) ─────────────────────────────────────────

if __name__ == "__main__":
    WORKSPACE = os.environ.get("TRSP_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    OUTPUT_DIR = os.path.join(WORKSPACE, "data", "processed")

    # Load preprocessed data
    X = np.load(os.path.join(OUTPUT_DIR, "X.npy"))
    y = np.load(os.path.join(OUTPUT_DIR, "y.npy"))
    s = np.load(os.path.join(OUTPUT_DIR, "subjects.npy"))

    print(f"Loaded: X={X.shape}, y={y.shape}, subjects={len(set(s.tolist()))} unique")
    print()

    # Quick dataset sanity check
    ds = RehabDataset(X, y)
    sample_x, sample_y = ds[0]
    print(f"Dataset length  : {len(ds)}")
    print(f"Sample X shape  : {sample_x.shape}  (C, T, V)")
    print(f"Sample y        : {sample_y.item()} ({CLASS_NAMES[sample_y.item()]})")
    print(f"Input shape     : {ds.input_shape}")
    print(f"Num classes     : {ds.num_classes}")
    print()

    # LOSO folds
    print("LOSO folds:")
    print(f"{'Fold':<5} {'Test Subject':<15} {'Train samples':<15} {'Test samples':<12} {'Test classes'}")
    print("-" * 70)

    for fold, (train_loader, test_loader, test_subj) in enumerate(get_loso_splits(X, y, s)):
        n_train = len(train_loader.dataset)
        n_test  = len(test_loader.dataset)
        test_y  = y[s == test_subj]
        test_classes = sorted(set(test_y.tolist()))
        test_class_names = [CLASS_NAMES[c] for c in test_classes]
        print(f"{fold+1:<5} {test_subj:<15} {n_train:<15} {n_test:<12} {test_class_names}")

    print(f"\nTotal folds: {fold + 1}")
