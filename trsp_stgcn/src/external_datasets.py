"""
external_datasets.py  --  KIMORE and IRDS loaders for external validation

Both datasets were recorded with a Kinect v2, so they use the same 25 joints in
the same order as TRSP (Kinect SDK JointType order, see utils.JOINT_NAMES).
The loaders turn every recording into the same 64-frame, stride-16 windows and
the same 9-D node features as preprocess_9d.py, after putting the skeleton on
TRSP's scale.

TRSP coordinate convention (measured on all 149 TRSP recordings, 2026-12-07):
  * every frame is scaled so that |ShoulderRight - ShoulderLeft| == 1.0 exactly
  * +X points from ShoulderLeft to ShoulderRight, +Y is up (Head above SpineBase)
  * the origin is near SpineShoulder (the pipeline re-centres on SpineBase anyway)
KIMORE and IRDS are raw Kinect camera space in metres (+X towards the subject's
right when they face the sensor, +Y up). `to_trsp_scale` divides each frame by
its shoulder width, which is all that is needed to match TRSP.

Labels
  KIMORE: clinical scores per subject and exercise (TS 0-50, PO 0-15, CF 0-35),
          group (CG-Expert, CG-NotExpert, GPP-Stroke, GPP-Parkinson,
          GPP-BackPain). No compensation labels and no frame labels.
  IRDS:   one correct (1) / incorrect (2) label per repetition file, from
          physiotherapists. Label 3 (too poor to label) is dropped. Patients are
          IDs 2xx, healthy 1xx and 3xx. The data descriptor does not say which
          five patients had a stroke, so stroke cannot be isolated.

Neither dataset can be used to train or test the 4-class compensation head
directly. Use them as external validation of the model's P(compensation)
score: KIMORE -> correlation with clinical scores and patient vs healthy
separation; IRDS -> AUC for correct vs incorrect repetitions.
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(__file__))
from utils import (  # noqa: E402
    NUM_JOINTS, WINDOW_SIZE, STRIDE,
    normalize_skeleton, compute_bone_features, compute_velocity,
    sliding_window_seq,
)

SHOULDER_LEFT, SHOULDER_RIGHT = 4, 8
_FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


# ── Generic helpers ───────────────────────────────────────────────────────────
def parse_joint_rows(rows, path="<rows>"):
    """
    rows: list of per-frame number lists. Accepts 75 values (x,y,z per joint),
    76 (a leading timestamp + 75) or 100 (x,y,z,tracking-state per joint).
    Returns (T, 25, 3) float32.
    """
    if not rows:
        raise ValueError(f"no skeleton rows in {path}")
    n = {len(r) for r in rows}
    if len(n) != 1:
        raise ValueError(f"rows of different lengths {sorted(n)[:5]} in {path}")
    n = n.pop()
    a = np.asarray(rows, dtype=np.float64)
    if n == 75:
        a = a.reshape(-1, NUM_JOINTS, 3)
    elif n == 76:
        a = a[:, 1:].reshape(-1, NUM_JOINTS, 3)
    elif n == 100:
        a = a.reshape(-1, NUM_JOINTS, 4)[:, :, :3]
    else:
        raise ValueError(f"{n} values per frame in {path}; expected 75, 76 or 100. "
                         "Run prepare_external.py --inspect on this file.")
    return a.astype(np.float32)


def drop_untracked_frames(seq, eps=1e-6):
    """Drop frames where the skeleton is missing (all zeros) or contains NaN."""
    ok = np.isfinite(seq).all(axis=(1, 2)) & (np.abs(seq).sum(axis=(1, 2)) > eps)
    return seq[ok]


def to_trsp_scale(seq, eps=1e-6):
    """Scale every frame so the shoulder width is 1, like TRSP. seq: (T, V, 3)."""
    w = np.linalg.norm(seq[:, SHOULDER_RIGHT] - seq[:, SHOULDER_LEFT], axis=-1)
    return (seq / np.maximum(w, eps)[:, None, None]).astype(np.float32)


def features_9d(seq):
    """Same 9-D features as preprocess_9d.py: [pos | bone | velocity]."""
    pos = normalize_skeleton(seq)
    return np.concatenate([pos, compute_bone_features(pos), compute_velocity(pos)],
                          axis=-1).astype(np.float32)


def windows(seq, window=WINDOW_SIZE, stride=STRIDE, short="pad"):
    """
    Split (T, V, C) into windows. A recording shorter than one window is
    edge-padded (repeat the last frame) when short="pad", or skipped ("skip").
    IRDS repetitions are often shorter than 64 frames at 30 fps.
    """
    T = seq.shape[0]
    if T >= window:
        return sliding_window_seq(seq, window, stride)
    if short == "skip" or T == 0:
        return []
    pad = np.repeat(seq[-1:], window - T, axis=0)
    return [np.concatenate([seq, pad], axis=0)]


def _build(recordings, short):
    """recordings: list of (seq (T,25,3) raw, meta dict). Returns X, window meta, rec meta."""
    X, wmeta, rmeta = [], [], []
    for rec_id, (seq, meta) in enumerate(recordings):
        n_raw = len(seq)
        seq = drop_untracked_frames(seq)
        ws = windows(features_9d(to_trsp_scale(seq)), short=short) if len(seq) else []
        rmeta.append({**meta, "rec_id": rec_id, "frames_raw": n_raw,
                      "frames_used": len(seq), "n_windows": len(ws)})
        for k, w in enumerate(ws):
            X.append(w)
            wmeta.append({**meta, "rec_id": rec_id, "window": k,
                          "padded": len(seq) < WINDOW_SIZE})
    X = (np.stack(X).astype(np.float32) if X
         else np.zeros((0, WINDOW_SIZE, NUM_JOINTS, 9), np.float32))
    return X, pd.DataFrame(wmeta), pd.DataFrame(rmeta)


# ── IRDS (IntelliRehabDS, Miron et al., Data 2021, Zenodo 4610859) ───────────
IRDS_GESTURES = {
    0: "ElbowFlexion_L", 1: "ElbowFlexion_R",
    2: "ShoulderFlexion_L", 3: "ShoulderFlexion_R",
    4: "ShoulderAbduction_L", 5: "ShoulderAbduction_R",
    6: "ShoulderForwardElevation", 7: "SideTap_L", 8: "SideTap_R",
}
IRDS_NAME = re.compile(
    r"^(?P<subject>\d+)_(?P<date>\d+)_(?P<gesture>\d+)_(?P<rep>\d+)_(?P<correct>\d+)_(?P<position>[A-Za-z-]+)$")
IRDS_EXCLUDE = {"217"}   # stopped mid-recording; excluded by the dataset authors


def parse_irds_name(path):
    m = IRDS_NAME.match(os.path.splitext(os.path.basename(path))[0])
    if not m:
        return None
    d = m.groupdict()
    subj = d["subject"]
    return {
        "dataset": "IRDS", "subject": f"IRDS_{subj}", "subject_id": subj,
        "group": "patient" if subj.startswith("2") else "healthy",
        "session": d["date"], "gesture": int(d["gesture"]),
        "gesture_name": IRDS_GESTURES.get(int(d["gesture"]), "unknown"),
        "rep": int(d["rep"]), "correct_label": int(d["correct"]),
        # 1 = correct, 2 = incorrect -> incorrect = 1 for AUC
        "incorrect": int(d["correct"] == "2"),
        "position": d["position"].lower(), "file": os.path.basename(path),
    }


def read_irds_file(path):
    """Simplified IRDS skeleton file: one line per frame, 25 joints x (x,y,z)."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            vals = _FLOAT.findall(line)
            if len(vals) >= 75:          # skip header / version / empty lines
                rows.append([float(v) for v in vals])
    return parse_joint_rows(rows, path)


def find_irds_files(root):
    """
    SkeletonData.zip has RawData/ and Simplified/ with the same 2,589 names.
    Only Simplified/ is read (one line per frame, 75 numbers); RawData/ lines
    hold "(JointName,Tracked,x,y,z,u,v)" groups plus a timestamp.
    """
    files = []
    for ext in ("txt", "csv"):
        files += glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
    files = [f for f in files if parse_irds_name(f)]
    simplified = [f for f in files if "simplified" in f.replace("\\", "/").lower()]
    return sorted(simplified or [f for f in files if "rawdata" not in f.lower()])


def load_irds(root, short="pad", keep_unlabelled=False, exclude=IRDS_EXCLUDE):
    """
    root: folder where SkeletonData.zip was extracted (searched recursively).
    Returns X (N,64,25,9), window meta DataFrame, recording meta DataFrame, skipped list.
    """
    recs, skipped = [], []
    for f in find_irds_files(root):
        meta = parse_irds_name(f)
        if meta["subject_id"] in exclude:
            skipped.append((meta["file"], "excluded subject"))
            continue
        if meta["correct_label"] not in (1, 2) and not keep_unlabelled:
            skipped.append((meta["file"], f"label {meta['correct_label']}"))
            continue
        try:
            recs.append((read_irds_file(f), meta))
        except ValueError as e:
            skipped.append((meta["file"], str(e)))
    if not recs:
        raise RuntimeError(f"no IRDS skeleton files found under {root}")
    return (*_build(recs, short), skipped)


# ── KIMORE (Capecci et al., IEEE TNSRE 2019) ─────────────────────────────────
KIMORE_EXERCISES = {
    1: "LiftingArms", 2: "LateralTrunkTilt", 3: "TrunkRotation",
    4: "PelvisRotation", 5: "Squatting",
}
KIMORE_GROUPS = ("Expert", "NotExpert", "Stroke", "Parkinson", "BackPain")
_KIM_SUBJ = re.compile(r"^[A-Za-z]+_ID\d+$")
_KIM_EX = re.compile(r"^Es(\d)$", re.I)
_KIM_SCORE = re.compile(r"\b(TS|PO|CF)\b.*?(\d)\s*$", re.I)


def _kimore_path_info(path, root):
    parts = os.path.relpath(path, root).replace("\\", "/").split("/")
    group = next((p for p in parts if p in KIMORE_GROUPS), None)
    subj = next((p for p in parts if _KIM_SUBJ.match(p)), None)
    ex = next((int(_KIM_EX.match(p).group(1)) for p in parts if _KIM_EX.match(p)), None)
    return group, subj, ex


def read_kimore_joints(path):
    """
    KIMORE Raw/JointPosition*.csv: one row per frame, 25 joints x (x,y,z,state),
    with a trailing comma and blank lines at the start. A few rows hold two
    tracked bodies (200 values); the body whose SpineBase is nearest the
    previous frame's is kept (the first body on the first frame).
    """
    rows, prev = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            vals = _FLOAT.findall(line)
            if not vals or len(vals) % 100:
                continue
            bodies = np.asarray(vals, dtype=np.float64).reshape(-1, 100)
            if len(bodies) > 1 and prev is not None:
                d = np.linalg.norm(bodies[:, :3] - prev, axis=1)
                body = bodies[int(np.argmin(d))]
            else:
                body = bodies[0]
            prev = body[:3]
            rows.append(body.tolist())
    return parse_joint_rows(rows, path)


def read_kimore_scores(xlsx_path):
    """
    ClinicalAssessment_<ID>.xlsx -> {exercise: {"TS":.., "PO":.., "CF":..}}.
    Columns look like 'clinical TS Ex#1'; matched by regex so small naming
    differences don't matter.
    """
    df = pd.read_excel(xlsx_path)
    out = {}
    for col in df.columns:
        m = _KIM_SCORE.search(str(col).strip())
        if m and len(df):
            v = pd.to_numeric(df[col].iloc[0], errors="coerce")
            out.setdefault(int(m.group(2)), {})[m.group(1).upper()] = float(v)
    return out


def load_kimore(root, short="pad"):
    """
    root: the extracted KIMORE folder (contains CG/ and/or GPP/; searched
    recursively). Returns X, window meta, recording meta, skipped list.
    Score columns are NaN where the xlsx is missing.
    """
    joint_files = sorted(glob.glob(os.path.join(root, "**", "JointPosition*.csv"),
                                   recursive=True))
    score_cache, recs, skipped = {}, [], []
    takes = {}
    for f in joint_files:
        group, subj, ex = _kimore_path_info(f, root)
        if subj is None or ex is None:
            skipped.append((f, "cannot read subject/exercise from path"))
            continue
        if ex not in KIMORE_EXERCISES:
            skipped.append((f, f"exercise Es{ex} is not one of the 5 protocol exercises"))
            continue
        base = re.sub(r"\(\d+\)(?=\.csv$)", "", f)
        if base != f and os.path.exists(base):
            skipped.append((f, "copy of " + os.path.basename(base)))
            continue
        takes.setdefault((subj, ex), []).append(f)
    for f in joint_files:
        group, subj, ex = _kimore_path_info(f, root)
        if f not in takes.get((subj, ex), []):
            continue
        if subj not in score_cache:
            # exact ID match: S_ID1 must not pick up S_ID10's file
            pat = re.compile(rf"ClinicalAssessment[_ ]*{re.escape(subj)}\.xlsx?$", re.I)
            xl = sorted(p for p in glob.glob(os.path.join(root, "**", "ClinicalAssessment*.xls*"),
                                             recursive=True) if pat.search(os.path.basename(p)))
            score_cache[subj] = read_kimore_scores(xl[0]) if xl else {}
        sc = score_cache[subj].get(ex, {})
        meta = {
            "dataset": "KIMORE", "subject": f"KIMORE_{subj}", "subject_id": subj,
            "group": group or "unknown",
            "patient": int(group in ("Stroke", "Parkinson", "BackPain")),
            "exercise": ex, "exercise_name": KIMORE_EXERCISES.get(ex, "unknown"),
            # some subject/exercise pairs were recorded more than once; all takes
            # are kept, numbered in time order (file names carry the time)
            "take": takes[(subj, ex)].index(f), "n_takes": len(takes[(subj, ex)]),
            "TS": sc.get("TS", np.nan), "PO": sc.get("PO", np.nan),
            "CF": sc.get("CF", np.nan), "file": os.path.relpath(f, root),
        }
        try:
            recs.append((read_kimore_joints(f), meta))
        except ValueError as e:
            skipped.append((f, str(e)))
    if not recs:
        raise RuntimeError(f"no KIMORE JointPosition*.csv files found under {root}")
    return (*_build(recs, short), skipped)
