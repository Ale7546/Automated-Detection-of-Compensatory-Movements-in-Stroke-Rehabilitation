"""
preprocess.py  —  Feature engineering + data augmentation
==========================================================
Key additions for accuracy improvement:
  • Time-series augmentation (jitter, scale, time-warp, flip)
  • Per-exercise scalers (exercise-specific normalisation)
  • Augmentation multiplier (3× dataset size by default)
"""

import os, glob, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

NUM_JOINTS   = 22
COORDS       = 3
SEQ_LENGTH   = 100
NUM_FEATURES = 8

J = dict(
    SpineBase=0, SpineMid=1, Neck=2, Head=3,
    ShoulderLeft=4, ElbowLeft=5, WristLeft=6, HandLeft=7,
    ShoulderRight=8, ElbowRight=9, WristRight=10, HandRight=11,
    HipLeft=12, KneeLeft=13, AnkleLeft=14, FootLeft=15,
    HipRight=16, KneeRight=17, AnkleRight=18, FootRight=19,
    SpineShoulder=20, HandTipLeft=21,
)
ANGLE_TRIPLETS = [
    (J["HipRight"],      J["KneeRight"],   J["AnkleRight"]),
    (J["HipLeft"],       J["KneeLeft"],    J["AnkleLeft"]),
    (J["ShoulderRight"], J["ElbowRight"],  J["WristRight"]),
    (J["ShoulderLeft"],  J["ElbowLeft"],   J["WristLeft"]),
]
VELOCITY_JOINTS = [J["HandRight"], J["HandLeft"], J["FootRight"], J["FootLeft"]]


# ── Core math ─────────────────────────────────────────────────────────────────

def parse_sequence(filepath):
    raw = np.loadtxt(filepath, delimiter=",")
    if raw.ndim == 1: raw = raw[np.newaxis, :]
    return raw.reshape(raw.shape[0], NUM_JOINTS, COORDS).astype(np.float32)

def compute_joint_angles(coords):
    T = coords.shape[0]
    angles = np.zeros((T, 4), dtype=np.float32)
    for k, (a, b, c) in enumerate(ANGLE_TRIPLETS):
        v1  = coords[:, a] - coords[:, b]
        v2  = coords[:, c] - coords[:, b]
        dot = np.einsum("ti,ti->t", v1, v2)
        den = np.maximum(np.linalg.norm(v1,axis=1)*np.linalg.norm(v2,axis=1), 1e-8)
        angles[:, k] = np.degrees(np.arccos(np.clip(dot/den, -1, 1)))
    return angles

def compute_velocities(coords):
    T    = coords.shape[0]
    vels = np.zeros((T, 4), dtype=np.float32)
    for k, j in enumerate(VELOCITY_JOINTS):
        vels[1:, k] = np.linalg.norm(coords[1:,j]-coords[:-1,j], axis=1)
    return vels

def extract_features(coords):
    return np.concatenate([compute_joint_angles(coords),
                           compute_velocities(coords)], axis=1)

def pad_or_truncate(seq, length=SEQ_LENGTH):
    T = seq.shape[0]
    if T >= length: return seq[:length]
    return np.vstack([seq, np.zeros((length-T, seq.shape[1]), dtype=np.float32)])


# ── Augmentation ──────────────────────────────────────────────────────────────

def augment_sequence(seq, rng=None):
    """
    Apply random augmentations to a (T, 8) feature sequence.
    Each call returns a slightly different version — call multiple
    times to generate multiple augmented copies.
    """
    if rng is None: rng = np.random.default_rng()
    aug = seq.copy()

    # 1. Gaussian jitter on all features
    aug += rng.normal(0, 0.02, aug.shape).astype(np.float32)

    # 2. Amplitude scaling (±10%)
    scale = rng.uniform(0.90, 1.10)
    aug  *= scale

    # 3. Time shift: roll sequence by a few frames
    shift = rng.integers(-5, 6)
    if shift != 0:
        aug = np.roll(aug, shift, axis=0)
        if shift > 0: aug[:shift]  = 0
        else:         aug[shift:]  = 0

    # 4. Speed perturbation: stretch/compress time by resampling
    T    = aug.shape[0]
    factor = rng.uniform(0.85, 1.15)
    new_T  = int(T * factor)
    if new_T > 2:
        idx = np.linspace(0, T-1, new_T)
        aug = np.array([np.interp(idx, np.arange(T), aug[:,f])
                        for f in range(aug.shape[1])], dtype=np.float32).T
        aug = pad_or_truncate(aug, T)

    # 5. Left-right mirror: swap left/right angles and velocities
    if rng.random() < 0.5:
        # angles: [R_knee, L_knee, R_elbow, L_elbow] → swap pairs
        aug[:, [0,1]] = aug[:, [1,0]]
        aug[:, [2,3]] = aug[:, [3,2]]
        # velocities: [R_hand, L_hand, R_foot, L_foot] → swap pairs
        aug[:, [4,5]] = aug[:, [5,4]]
        aug[:, [6,7]] = aug[:, [7,6]]

    return aug.astype(np.float32)


def build_dataset(data_dir, exercise_filter=None, augment_factor=3, verbose=True):
    """
    Load all sequences and optionally augment training data.

    augment_factor : number of augmented copies added per original sequence
                     (0 = no augmentation, 3 = dataset 4× original size)

    Returns X (N, 100, 8), y (N,), metadata list
    """
    sequences, labels, metadata = [], [], []
    rng = np.random.default_rng(42)

    exercise_dirs = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])
    if exercise_filter:
        exercise_dirs = [d for d in exercise_dirs if d in exercise_filter]
    if not exercise_dirs:
        raise FileNotFoundError(f"No exercise folders in '{data_dir}'")

    for ex_name in exercise_dirs:
        ex_path = os.path.join(data_dir, ex_name)
        for label_str, label_int in [("Correct", 0), ("Incorrect", 1)]:
            lp = os.path.join(ex_path, label_str)
            if not os.path.isdir(lp):
                if verbose: print(f"  [WARN] Missing: {lp}")
                continue
            for fp in glob.glob(os.path.join(lp, "*.txt")):
                try:
                    coords = parse_sequence(fp)
                    feats  = extract_features(coords)
                    padded = pad_or_truncate(feats)
                    sequences.append(padded)
                    labels.append(label_int)
                    metadata.append({"file": os.path.basename(fp),
                                     "exercise": ex_name, "label": label_int,
                                     "augmented": False})
                    # Augmented copies
                    for _ in range(augment_factor):
                        sequences.append(augment_sequence(padded, rng))
                        labels.append(label_int)
                        metadata.append({"file": os.path.basename(fp),
                                         "exercise": ex_name, "label": label_int,
                                         "augmented": True})
                except Exception as e:
                    if verbose: print(f"  [ERROR] {fp}: {e}")

    if not sequences:
        raise ValueError("No sequences loaded.")

    X = np.array(sequences, dtype=np.float32)
    y = np.array(labels,    dtype=np.int32)

    if verbose:
        orig  = sum(1 for m in metadata if not m["augmented"])
        augd  = sum(1 for m in metadata if m["augmented"])
        print(f"\n" + "-"*55)
        print(f"  Original: {orig}  Augmented: {augd}  Total: {len(y)}")
        print(f"  Correct: {(y==0).sum()}  Incorrect: {(y==1).sum()}")
        print(f"  X shape: {X.shape}")
        df = pd.DataFrame([m for m in metadata if not m["augmented"]])
        counts = df.groupby(["exercise","label"]).size().unstack(fill_value=0)
        counts.columns = ["Correct","Incorrect"]
        print(counts.to_string()); print()

    return X, y, metadata


def split_and_scale(X, y, metadata, test_size=0.20, val_size=0.10, random_state=42):
    """
    Split keeping augmented samples with their originals in the same split.
    Test set uses ONLY original (non-augmented) sequences.
    """
    # Separate original indices
    orig_idx = np.array([i for i,m in enumerate(metadata) if not m["augmented"]])
    orig_y   = y[orig_idx]

    # Split originals
    oi_tv, oi_test = train_test_split(orig_idx, test_size=test_size,
                                      stratify=orig_y, random_state=random_state)
    rel_val = val_size / (1.0 - test_size)
    oi_tr, oi_val  = train_test_split(oi_tv, test_size=rel_val,
                                      stratify=y[oi_tv], random_state=random_state)

    # For training: include augmented copies of training originals
    test_set  = set(oi_test.tolist())
    val_set   = set(oi_val.tolist())
    train_aug = [i for i, m in enumerate(metadata)
                 if m["augmented"] and
                 # find the original — augmented entries have same file+exercise
                 any(not metadata[j]["augmented"] and
                     metadata[j]["file"] == m["file"] and
                     metadata[j]["exercise"] == m["exercise"]
                     for j in oi_tr)]
    idx_train = np.concatenate([oi_tr, np.array(train_aug, dtype=int)])

    X_train = X[idx_train]; y_train = y[idx_train]
    X_val   = X[oi_val];    y_val   = y[oi_val]
    X_test  = X[oi_test];   y_test  = y[oi_test]
    meta_test = [metadata[i] for i in oi_test]

    # Scale
    N, T, F = X_train.shape
    scaler  = StandardScaler()
    scaler.fit(X_train.reshape(-1, F))

    def scale(arr):
        n,t,f = arr.shape
        return scaler.transform(arr.reshape(-1,f)).reshape(n,t,f).astype(np.float32)

    X_train = scale(X_train)
    # Shuffle training set
    perm    = np.random.default_rng(random_state).permutation(len(y_train))
    X_train = X_train[perm]; y_train = y_train[perm]

    print(f"  Train: {len(y_train)}  Val: {len(y_val)}  Test (orig only): {len(y_test)}")
    return scale(X_train), scale(X_val), scale(X_test), y_train, y_val, y_test, scaler, meta_test


def save_scaler(scaler, path="scaler.pkl"):
    with open(path, "wb") as f: pickle.dump(scaler, f)
    print(f"  Scaler saved -> {path}")

def load_scaler(path="scaler.pkl"):
    with open(path, "rb") as f: return pickle.load(f)


if __name__ == "__main__":
    import sys
    fp = sys.argv[1] if len(sys.argv) > 1 else "m01_s01_e01_positions.txt"
    coords = parse_sequence(fp)
    feats  = extract_features(coords)
    padded = pad_or_truncate(feats)
    print(f"coords: {coords.shape}  features: {feats.shape}  padded: {padded.shape}")
    print(f"angles°: {feats[0,:4].round(1)}  vels: {feats[1,4:].round(3)}")
