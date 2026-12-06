"""
augment.py  --  Skeleton Data Augmentation for ST-GCN Training

Augmentation applied ONLY to minority class samples (ShoulderElev,
TrunkRotation, TrunkLean) to address class imbalance.

Three augmentation types:
    1. Random Y-axis rotation (±10 degrees)  -- simulates different camera angles
    2. Gaussian coordinate jitter (sigma=0.01) -- simulates sensor noise
    3. Random temporal shift (±4 frames)      -- simulates timing variation

Strategy:
    - Each minority class window is duplicated 2x with random augmentations
    - This triples the minority class count before training:
        ShoulderElev:  271 -> 813
        TrunkRotation: 440 -> 1320
        TrunkLean:     234 -> 702
    - Correct class stays untouched (already dominant)
    - New effective ratio: ~1.5:1 instead of 12:1
"""

import numpy as np


# ── Individual Augmentations ──────────────────────────────────────────────────

def rotate_y(window, max_angle_deg=10.0):
    """
    Rotate skeleton around the Y (vertical) axis by a random angle.

    window: np.array (T, V, C) -- C must be >= 3 (first 3 are XYZ)
    returns: augmented window same shape
    """
    angle = np.random.uniform(-max_angle_deg, max_angle_deg) * np.pi / 180.0
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    R = np.array([[cos_a, 0, sin_a],
                  [0,     1, 0    ],
                  [-sin_a,0, cos_a]], dtype=np.float32)

    out = window.copy()
    # Rotate the first 3 channels (position XYZ)
    out[..., :3] = window[..., :3] @ R.T   # (T, V, 3) @ (3, 3) -> (T, V, 3)
    # If bone vectors are channels 3:6, rotate those too
    if window.shape[-1] >= 6:
        out[..., 3:6] = window[..., 3:6] @ R.T
    return out


def jitter(window, sigma=0.01):
    """
    Add Gaussian noise to joint positions (and bone vectors).
    Simulates sensor measurement noise.

    window: np.array (T, V, C)
    returns: augmented window same shape
    """
    out = window.copy()
    noise = np.random.randn(*window.shape).astype(np.float32) * sigma
    # Only jitter spatial channels (pos + bone), not velocity
    channels = min(6, window.shape[-1])
    out[..., :channels] += noise[..., :channels]
    return out


def temporal_shift(window, max_shift=4):
    """
    Randomly shift the window in time by padding/cropping.
    Simulates slight timing variation in movement onset.

    window: np.array (T, V, C)
    returns: same shape, content shifted
    """
    T = window.shape[0]
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift == 0:
        return window.copy()

    out = np.zeros_like(window)
    if shift > 0:
        # Shift forward: pad beginning with first frame
        out[shift:] = window[:T - shift]
        out[:shift]  = window[0:1]          # repeat first frame
    else:
        # Shift backward: pad end with last frame
        shift = -shift
        out[:T - shift] = window[shift:]
        out[T - shift:] = window[-1:]       # repeat last frame
    return out


def augment_window(window, p_rotate=0.7, p_jitter=0.7, p_shift=0.5):
    """
    Apply a random combination of augmentations to one window.

    Each transform is applied independently with its probability.
    At least one transform is always applied.
    """
    out = window.copy()
    applied = 0

    if np.random.rand() < p_rotate:
        out = rotate_y(out)
        applied += 1
    if np.random.rand() < p_jitter:
        out = jitter(out)
        applied += 1
    if np.random.rand() < p_shift:
        out = temporal_shift(out)
        applied += 1

    # Ensure at least one augmentation was applied
    if applied == 0:
        out = jitter(out)

    return out


# ── Dataset-Level Augmentation ────────────────────────────────────────────────

def augment_minority_classes(X, y, minority_classes=(1, 2, 3), copies=2):
    """
    Augment minority class samples by generating `copies` additional
    augmented versions of each minority sample.

    Args:
        X            : np.array (N, T, V, C)
        y            : np.array (N,)
        minority_classes : tuple of class indices to augment
        copies       : int, number of augmented copies per sample

    Returns:
        X_aug : np.array (N + M, T, V, C)   M = sum of minority copies
        y_aug : np.array (N + M,)
    """
    X_extra = []
    y_extra = []

    for cls in minority_classes:
        mask = y == cls
        X_cls = X[mask]                     # (n_cls, T, V, C)
        n_cls = len(X_cls)

        print(f"    Class {cls}: {n_cls} -> {n_cls + n_cls*copies} "
              f"(+{n_cls*copies} augmented)")

        for _ in range(copies):
            for window in X_cls:
                aug = augment_window(window)
                X_extra.append(aug)
                y_extra.append(cls)

    if not X_extra:
        return X, y

    X_aug = np.concatenate([X, np.stack(X_extra, axis=0)], axis=0)
    y_aug = np.concatenate([y, np.array(y_extra, dtype=y.dtype)], axis=0)

    # Shuffle so augmented samples are interspersed
    idx = np.random.permutation(len(X_aug))
    return X_aug[idx], y_aug[idx]
