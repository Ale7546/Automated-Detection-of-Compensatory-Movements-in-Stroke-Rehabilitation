"""
utils.py  —  Shared constants and helper functions
Kinect v2 joint definitions, skeleton normalization, bone features.
"""

import numpy as np

# ── Kinect v2 Joint Names (index → name) ────────────────────────────────────
JOINT_NAMES = [
    "SpineBase",    # 0
    "SpineMid",     # 1
    "Neck",         # 2
    "Head",         # 3
    "ShoulderLeft", # 4
    "ElbowLeft",    # 5
    "WristLeft",    # 6
    "HandLeft",     # 7
    "ShoulderRight",# 8
    "ElbowRight",   # 9
    "WristRight",   # 10
    "HandRight",    # 11
    "HipLeft",      # 12
    "KneeLeft",     # 13
    "AnkleLeft",    # 14
    "FootLeft",     # 15
    "HipRight",     # 16
    "KneeRight",    # 17
    "AnkleRight",   # 18
    "FootRight",    # 19
    "SpineShoulder",# 20
    "HandTipLeft",  # 21
    "ThumbLeft",    # 22
    "HandTipRight", # 23
    "ThumbRight",   # 24
]

NUM_JOINTS = 25
WINDOW_SIZE = 64
STRIDE = 16


# Kinect v2 parent joint map (joint_index → parent_index)
# Used for bone vector computation
JOINT_PARENTS = [
    0,   # 0  SpineBase      → self
    0,   # 1  SpineMid       → SpineBase
    20,  # 2  Neck           → SpineShoulder
    2,   # 3  Head           → Neck
    20,  # 4  ShoulderLeft   → SpineShoulder
    4,   # 5  ElbowLeft      → ShoulderLeft
    5,   # 6  WristLeft      → ElbowLeft
    6,   # 7  HandLeft       → WristLeft
    20,  # 8  ShoulderRight  → SpineShoulder
    8,   # 9  ElbowRight     → ShoulderRight
    9,   # 10 WristRight     → ElbowRight
    10,  # 11 HandRight      → WristRight
    0,   # 12 HipLeft        → SpineBase
    12,  # 13 KneeLeft       → HipLeft
    13,  # 14 AnkleLeft      → KneeLeft
    14,  # 15 FootLeft       → AnkleLeft
    0,   # 16 HipRight       → SpineBase
    16,  # 17 KneeRight      → HipRight
    17,  # 18 AnkleRight     → KneeRight
    18,  # 19 FootRight      → AnkleRight
    1,   # 20 SpineShoulder  → SpineMid
    7,   # 21 HandTipLeft    → HandLeft
    6,   # 22 ThumbLeft      → WristLeft
    11,  # 23 HandTipRight   → HandRight
    10,  # 24 ThumbRight     → WristRight
]

# Adjacency edge list (pairs of connected joints)
EDGES = [
    (0, 1), (1, 20), (20, 2), (2, 3),          # Spine → Head
    (20, 4), (4, 5), (5, 6), (6, 7),            # Left arm
    (7, 21), (6, 22),                           # Left hand tips
    (20, 8), (8, 9), (9, 10), (10, 11),         # Right arm
    (11, 23), (10, 24),                         # Right hand tips
    (0, 12), (12, 13), (13, 14), (14, 15),      # Left leg
    (0, 16), (16, 17), (17, 18), (18, 19),      # Right leg
]

# Class label map
CLASS_NAMES = {
    0: "Correct",
    1: "ShoulderElev",
    2: "TrunkRotation",
    3: "TrunkLean",
}

RAW_TO_CLASS = {1: 0, 2: 1, 3: 2, 4: 3}

COMP_LABELS = {
    "Rch_Fwr_Bck_L": 0, "Rch_Fwr_Bck_R": 0,
    "Rch_Sd2Sd_Bck_L": 0, "Rch_Sd2Sd_Bck_R": 0,
    "Rch_Fwr_Bck_ShElev_L": 1, "Rch_Fwr_Bck_ShElev_R": 1,
    "Rch_Fwr_Bck_TrRot_L": 2, "Rch_Fwr_Bck_TrRot_R": 2,
    "Rch_Sd2Sd_Bck_TrRot_L": 2, "Rch_Sd2Sd_Bck_TrRot_R": 2,
    "Rch_Fwr_Bck_LnFwr_L": 3, "Rch_Fwr_Bck_LnFwr_R": 3,
}

def strip_exercise_suffix(ex_name: str) -> str:
    parts = ex_name.split("_")
    if parts[-1].isdigit():
        return "_".join(parts[:-1])
    return ex_name

def sliding_window_seq(seq, window_size=64, stride=16):
    T = seq.shape[0]
    windows = []
    for start in range(0, T - window_size + 1, stride):
        windows.append(seq[start : start + window_size])
    return windows

def sliding_window_labels(labels, window_size=64, stride=16):
    T = len(labels)
    window_lbls = []
    for start in range(0, T - window_size + 1, stride):
        win_lbl = labels[start : start + window_size]
        vals, counts = np.unique(win_lbl, return_counts=True)
        window_lbls.append(vals[np.argmax(counts)])
    return window_lbls

# Class weights for weighted cross-entropy (inverse frequency from Phase 2)
CLASS_WEIGHTS = [1.0, 11.0, 6.8, 12.7]



def normalize_skeleton(seq):
    """
    Center all joints relative to SpineBase (joint 0) per frame.
    Removes camera-position bias.
    seq: np.array (T, V, 3)
    returns: np.array (T, V, 3)
    """
    spine_base = seq[:, 0:1, :]     # (T, 1, 3)
    return seq - spine_base


def compute_bone_features(seq):
    """
    Compute bone vectors = joint_pos - parent_pos per frame.
    seq: np.array (T, V, 3)
    returns: np.array (T, V, 3)
    """
    bones = np.zeros_like(seq)
    for j, p in enumerate(JOINT_PARENTS):
        bones[:, j, :] = seq[:, j, :] - seq[:, p, :]
    return bones


def build_adjacency_matrix(num_joints=NUM_JOINTS, edges=EDGES, self_loops=True):
    """
    Build normalised adjacency matrix for GCN.
    Returns: np.array (num_joints, num_joints)
    """
    A = np.zeros((num_joints, num_joints), dtype=np.float32)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    if self_loops:
        np.fill_diagonal(A, 1.0)
    # Symmetric normalisation: D^(-1/2) A D^(-1/2)
    D = np.diag(A.sum(axis=1) ** -0.5)
    A_norm = D @ A @ D
    return A_norm


def compute_velocity(seq):
    """
    Compute frame-to-frame joint velocity.
    vel[t] = pos[t] - pos[t-1]; vel[0] = zeros (no previous frame).

    seq: np.array (T, V, 3)  -- normalized joint positions
    returns: np.array (T, V, 3)
    """
    vel = np.zeros_like(seq)
    vel[1:] = seq[1:] - seq[:-1]   # forward difference
    return vel

