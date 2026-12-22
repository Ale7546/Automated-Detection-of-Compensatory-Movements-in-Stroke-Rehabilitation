"""Tests for the KIMORE / IRDS loaders on small synthetic files in the documented formats."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import external_datasets as ed  # noqa: E402


def skeleton(T, shoulder_width=0.36, seed=0):
    """Plausible Kinect camera-space skeleton in metres, (T, 25, 3)."""
    rng = np.random.default_rng(seed)
    base = np.zeros((25, 3))
    base[:, 2] = 2.0                                  # ~2 m from the sensor
    base[0, 1], base[1, 1], base[20, 1], base[2, 1], base[3, 1] = 0.0, 0.25, 0.5, 0.55, 0.65
    base[4] += [-shoulder_width / 2, 0.48, 0]
    base[8] += [shoulder_width / 2, 0.48, 0]
    for j in range(25):
        if j not in (0, 1, 2, 3, 4, 8, 20):
            base[j] += rng.normal(0, 0.2, 3)
    seq = base[None] + rng.normal(0, 0.005, (T, 25, 3))
    return seq


def write_irds(path, seq, header=True):
    with open(path, "w") as f:
        if header:
            f.write("Version0.1\n")
        for fr in seq:
            f.write(",".join(f"{v:.6f}" for v in fr.reshape(-1)) + "\n")


def write_kimore(path, seq, zeros_first=2):
    rows = []
    for _ in range(zeros_first):
        rows.append(",".join(["0"] * 100) + ",")
    for fr in seq:
        vals = []
        for j in fr:
            vals += [f"{j[0]:.6f}", f"{j[1]:.6f}", f"{j[2]:.6f}", "2"]
        rows.append(",".join(vals) + ",")       # trailing comma -> empty column
    with open(path, "w") as f:
        f.write("\n".join(rows) + "\n")


# ── unit tests ────────────────────────────────────────────────────────────────
def test_parse_joint_rows_formats():
    s = skeleton(5)
    a75 = s.reshape(5, 75)
    assert np.allclose(ed.parse_joint_rows(a75.tolist()), s, atol=1e-5)
    a76 = np.c_[np.arange(5), a75]
    assert np.allclose(ed.parse_joint_rows(a76.tolist()), s, atol=1e-5)
    a100 = np.concatenate([s, np.full((5, 25, 1), 2.0)], -1).reshape(5, 100)
    assert np.allclose(ed.parse_joint_rows(a100.tolist()), s, atol=1e-5)
    with pytest.raises(ValueError):
        ed.parse_joint_rows([[0.0] * 80])


def test_trsp_scale_gives_unit_shoulder_width():
    s = ed.to_trsp_scale(skeleton(10, shoulder_width=0.4))
    w = np.linalg.norm(s[:, 8] - s[:, 4], axis=-1)
    assert np.allclose(w, 1.0, atol=1e-5)


def test_short_recordings_are_padded_or_skipped():
    f = ed.features_9d(skeleton(40))
    w = ed.windows(f, short="pad")
    assert len(w) == 1 and w[0].shape == (64, 25, 9)
    assert np.allclose(w[0][40:], w[0][39])
    assert ed.windows(f, short="skip") == []
    assert len(ed.windows(ed.features_9d(skeleton(64 + 16 * 3)))) == 4


def test_features_match_preprocess_9d():
    seq = skeleton(70)
    f = ed.features_9d(seq)
    pos = seq - seq[:, :1]
    assert np.allclose(f[..., :3], pos, atol=1e-5)
    assert np.allclose(f[1:, :, 6:], pos[1:] - pos[:-1], atol=1e-5)
    assert np.allclose(f[0, :, 6:], 0)


def test_irds_name_parsing():
    m = ed.parse_irds_name("data/303_18_4_10_1_stand.txt")
    assert m["subject"] == "IRDS_303" and m["group"] == "healthy"
    assert m["gesture"] == 4 and m["gesture_name"] == "ShoulderAbduction_L"
    assert m["correct_label"] == 1 and m["incorrect"] == 0 and m["position"] == "stand"
    m = ed.parse_irds_name("205_3_6_2_2_chair.txt")
    assert m["group"] == "patient" and m["incorrect"] == 1
    assert ed.parse_irds_name("214_18_0_1_2_Stand-frame.txt")["position"] == "stand-frame"
    assert ed.parse_irds_name("readme.txt") is None


# ── end-to-end ────────────────────────────────────────────────────────────────
@pytest.fixture
def irds_root(tmp_path):
    d = tmp_path / "SkeletonData" / "Simplified"
    d.mkdir(parents=True)
    raw = tmp_path / "SkeletonData" / "RawData"            # same names, other format: ignored
    raw.mkdir(parents=True)
    (raw / "101_1_0_1_1_stand.txt").write_text(
        "Version0.1\n35578,4,4113," + ",".join(["(SpineBase,Tracked,1,2,3,4,5)"] * 25) + "\n")
    write_irds(d / "101_1_0_1_1_stand.txt", skeleton(90, seed=1))
    write_irds(d / "205_2_3_1_2_chair.txt", skeleton(45, seed=2), header=False)
    write_irds(d / "205_2_3_2_3_chair.txt", skeleton(80, seed=3))       # label 3: dropped
    write_irds(d / "217_1_0_1_1_stand.txt", skeleton(80, seed=4))       # excluded subject
    (tmp_path / "readme.txt").write_text("not skeleton data")
    return tmp_path


def test_load_irds(irds_root):
    X, wm, rm, skipped = ed.load_irds(str(irds_root))
    assert X.shape[1:] == (64, 25, 9) and not np.isnan(X).any()
    assert set(rm["subject"]) == {"IRDS_101", "IRDS_205"}
    assert rm.set_index("subject").loc["IRDS_101", "n_windows"] == 2     # 90 frames
    assert rm.set_index("subject").loc["IRDS_205", "n_windows"] == 1     # 45 frames, padded
    assert len(X) == len(wm) == 3
    assert wm["padded"].sum() == 1
    assert len(skipped) == 2


@pytest.fixture
def kimore_root(tmp_path):
    root = tmp_path / "KIMORE"
    for grp, sub, ts in [("CG/Expert", "E_ID1", 49.0), ("GPP/Stroke", "S_ID1", 30.0),
                         ("GPP/Stroke", "S_ID10", 20.0)]:
        for ex in (1, 3):
            raw = root / grp / sub / f"Es{ex}" / "Raw"
            raw.mkdir(parents=True)
            write_kimore(raw / "JointPosition071016 112233.csv", skeleton(100, seed=ex))
            if sub == "S_ID1" and ex == 3:     # duplicate copy and a second take
                write_kimore(raw / "JointPosition071016 112233(1).csv", skeleton(100, seed=ex))
                write_kimore(raw / "JointPosition071016 113000.csv", skeleton(80, seed=9))
            lab = root / grp / sub / f"Es{ex}" / "Label"
            lab.mkdir(parents=True)
            cols = {}
            for k in range(1, 6):
                cols[f"clinical TS Ex#{k}"] = [ts + k]
                cols[f"clinical PO Ex#{k}"] = [ts / 2]
                cols[f"clinical CF Ex#{k}"] = [ts / 4]
            pd.DataFrame({"Subject ID": [sub], **cols}).to_excel(
                lab / f"ClinicalAssessment_{sub}.xlsx", index=False)
    es6 = root / "CG/Expert/E_ID1/Es6"          # not a protocol exercise
    es6.mkdir(parents=True)
    write_kimore(es6 / "JointPosition071016 120000.csv", skeleton(100))
    return root


def test_two_bodies_keep_the_tracked_subject(tmp_path):
    a, b = skeleton(5, seed=1), skeleton(5, seed=2) + np.array([1.5, 0, 0.5])
    lines = []
    for t in range(5):
        def flat(fr):
            return ",".join(f"{v:.6f}" for j in fr for v in (*j, 2))
        lines.append(flat(a[t]) + "," + (flat(b[t]) + "," if t == 2 else ""))
    p = tmp_path / "JointPosition.csv"
    p.write_text("\n\n" + "\n".join(lines) + "\n")
    seq = ed.read_kimore_joints(str(p))
    assert seq.shape == (5, 25, 3) and np.allclose(seq, a, atol=1e-5)
    lines[2] = flat(b[2]) + "," + flat(a[2]) + ","          # other body first
    p.write_text("\n".join(lines) + "\n")
    assert np.allclose(ed.read_kimore_joints(str(p)), a, atol=1e-5)


def test_load_kimore(kimore_root):
    X, wm, rm, skipped = ed.load_kimore(str(kimore_root))
    assert X.shape[1:] == (64, 25, 9) and not np.isnan(X).any()
    reasons = sorted(r for _, r in skipped)
    assert len(reasons) == 2 and reasons[0].startswith("copy of") and "Es6" in reasons[1]
    assert len(rm) == 7
    s13 = rm[(rm.subject_id == "S_ID1") & (rm.exercise == 3)]
    assert list(s13["take"]) == [0, 1] and set(s13["n_takes"]) == {2}
    assert (s13["TS"] == 33.0).all()                  # not S_ID10's 23.0
    r = rm[rm["take"] == 0].set_index(["subject_id", "exercise"])
    assert r.loc[("S_ID10", 3), "TS"] == 23.0
    assert r.loc[("E_ID1", 1), "group"] == "Expert" and r.loc[("E_ID1", 1), "patient"] == 0
    assert r.loc[("S_ID1", 1), "patient"] == 1
    assert (rm[rm["take"] == 0]["frames_used"] == 100).all()   # zero frames dropped
    assert r.loc[("S_ID1", 3), "exercise_name"] == "TrunkRotation"


def test_cli(kimore_root, tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "prepare_external.py"), "kimore",
                        "--root", str(kimore_root), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    X = np.load(out / "X_9d.npy")
    s = np.load(out / "subjects.npy")
    assert len(X) == len(s) == len(pd.read_csv(out / "windows.csv"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "prepare_external.py"), "kimore",
                        "--root", str(kimore_root), "--inspect"], capture_output=True, text=True)
    assert r.returncode == 0 and "parsed (100, 25, 3)" in r.stdout
