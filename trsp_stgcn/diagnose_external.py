"""
diagnose_external.py  --  why does the final model (not) transfer? EXPLORATORY.

    python trsp_stgcn/diagnose_external.py --trsp <processed> --kimore <dir> --irds <dir> \\
        [--model-dir final_model/s4_ntu_s1] --out external_diagnosis

Written on 2026-12-23, after the primary external tests had been run and seen.
Nothing here replaces or changes those tests, and no number from this script
may be used to pick a better-looking external result.

1. geometry.csv: the inputs the model receives (after prepare_positions), per
   dataset and exercise. A wrong axis, joint order or left/right mapping shows
   as a flipped sign; posture, proportions and speed show as shifted values.
2. perturb.csv (with --model-dir): mean class probabilities when one property
   of the input is changed. On TRSP the model was trained on these windows, so
   only the change matters, not the level.
Only group means are written, no per-person data.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from eval_external import P_COLS, load_models, predict_windows  # noqa: E402
from src.msgcn import prepare_positions                        # noqa: E402

LEFT = [4, 5, 6, 7, 12, 13, 14, 15, 21, 22]
RIGHT = [8, 9, 10, 11, 16, 17, 18, 19, 23, 24]
LEGS = [13, 14, 15, 17, 18, 19]


def geometry(P):
    """One row per window; P is centred on SpineBase, unit = spine length."""
    d = lambda a, b: np.linalg.norm(P[:, :, a] - P[:, :, b], axis=-1).mean(1)
    m = lambda j, k: P[:, :, j, k].mean(1)
    thigh = (P[:, :, [13, 17]] - P[:, :, [12, 16]]).mean(2)
    v = np.linalg.norm(np.diff(P, axis=1), axis=-1).mean(1)
    hands = P[:, :, [7, 11]]
    return pd.DataFrame({
        # signs: must agree between datasets
        "shoulderR_minus_L_x": m(8, 0) - m(4, 0),
        "hipR_minus_L_x": m(16, 0) - m(12, 0),
        "head_y": m(3, 1),
        "toes_minus_ankles_z": (m(15, 2) + m(19, 2) - m(14, 2) - m(18, 2)) / 2,
        "knees_minus_hips_z": thigh[:, :, 2].mean(1),
        "hands_z": hands[..., 2].mean((1, 2)),
        # posture and proportions
        "thigh_down": (-thigh[:, :, 1] / np.linalg.norm(thigh, axis=-1)).mean(1),
        "shoulder_width": d(4, 8), "hip_width": d(12, 16), "upper_arm": d(4, 5),
        "forearm": d(5, 6), "thigh_len": d(12, 13), "shin_len": d(13, 14),
        "neck_to_head": d(20, 3),
        # movement
        "hands_max_y": hands[..., 1].max((1, 2)),
        "trunk_forward_z": m(20, 2),
        "speed_hands": v[:, [7, 11]].mean(1), "speed_legs": v[:, LEGS].mean(1),
        "speed_trunk": v[:, [1, 20]].mean(1),
    })


def perturbations(ref):
    """name -> function on prepared positions. ref: mean TRSP pose (V, 3)."""
    def mirror(P):
        Q = P.copy()
        Q[:, :, LEFT + RIGHT] = P[:, :, RIGHT + LEFT]
        Q[..., 0] *= -1
        return Q

    def swap(P):
        Q = P.copy()
        Q[:, :, LEFT + RIGHT] = P[:, :, RIGHT + LEFT]
        return Q

    def axis(k):
        return lambda P: P * np.where(np.arange(3) == k, -1, 1).astype(np.float32)

    def legs(P):
        Q = P.copy()
        Q[:, :, LEGS] = ref[LEGS]
        return Q

    def offset(P):
        return P - P.mean((0, 1), keepdims=True) + ref

    def speed(f):
        t = np.arange(64) * f
        t = np.abs((t + 63) % 126 - 63)          # reflect at the ends
        lo = np.floor(t).astype(int)
        hi, w = np.minimum(lo + 1, 63), (t - lo).astype(np.float32)[None, :, None, None]
        return lambda P: P[:, lo] * (1 - w) + P[:, hi] * w

    return {"as is": lambda P: P, "mirrored body": mirror, "left/right labels swapped": swap,
            "x flipped": axis(0), "z flipped": axis(2), "legs = mean TRSP legs": legs,
            "mean pose = mean TRSP pose": offset, "half speed": speed(0.5),
            "double speed": speed(2.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trsp", required=True)
    ap.add_argument("--kimore")
    ap.add_argument("--irds")
    ap.add_argument("--model-dir")
    ap.add_argument("--max-windows", type=int, default=800, help="per group, for the model part")
    ap.add_argument("--out", default="external_diagnosis")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    groups = {}
    P = prepare_positions(np.load(os.path.join(a.trsp, "X_9d.npy"), mmap_mode="r")[..., :3])
    y = np.load(os.path.join(a.trsp, "y.npy"))
    s = np.load(os.path.join(a.trsp, "subjects.npy")).astype(str)
    ref = P.mean((0, 1))
    pat = np.char.startswith(s, "P")
    groups["TRSP healthy, Correct"] = P[~pat & (y == 0)]
    groups["TRSP patients, Correct"] = P[pat & (y == 0)]
    groups["TRSP compensation"] = P[y > 0]
    if a.kimore:
        P = prepare_positions(np.load(os.path.join(a.kimore, "X_9d.npy"), mmap_mode="r")[..., :3])
        w = pd.read_csv(os.path.join(a.kimore, "windows.csv"))
        for ex in sorted(w.exercise.unique()):
            groups[f"KIMORE healthy Es{ex}"] = P[(w.exercise == ex) & (w.patient == 0)]
        groups["KIMORE stroke Es1"] = P[(w.exercise == 1) & (w.group == "Stroke")]
    if a.irds:
        P = prepare_positions(np.load(os.path.join(a.irds, "X_9d.npy"), mmap_mode="r")[..., :3])
        w = pd.read_csv(os.path.join(a.irds, "windows.csv"))
        for pos in sorted(w.position.unique()):
            groups[f"IRDS {pos}, correct"] = P[(w.position == pos) & (w.incorrect == 0)]
        groups["IRDS incorrect"] = P[w.incorrect == 1]
    groups = {k: v for k, v in groups.items() if len(v)}

    pd.options.display.width = 250
    g = pd.DataFrame({k: geometry(v).median() for k, v in groups.items()}).T
    g.insert(0, "windows", [len(v) for v in groups.values()])
    g.round(3).to_csv(os.path.join(a.out, "geometry.csv"))
    print(g.round(2).T.to_string())
    if not a.model_dir:
        return
    models, _ = load_models(a.model_dir, torch.device(a.device))
    rng, rows = np.random.default_rng(0), []
    for name, v in groups.items():
        v = v[rng.permutation(len(v))[:a.max_windows]]
        for change, f in perturbations(ref).items():
            p = predict_windows(models, f(v).astype(np.float32), torch.device(a.device)).mean(0)
            rows.append({"group": name, "change": change, **dict(zip(P_COLS, p.mean(0)))})
    r = pd.DataFrame(rows)
    r.round(3).to_csv(os.path.join(a.out, "perturb.csv"), index=False)
    print(r.pivot(index="group", columns="change", values="p_Correct").round(2).to_string())
    print(r[r.change == "as is"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
