"""Seed ensemble of a finished LOSO run: average the class probabilities of all seeds.

Reads <run>/seed_*/predictions.csv (written by run_loso.py, with p_<class> columns),
averages the probabilities per window over seeds, takes the argmax, and writes a run
dir in the same layout (<out>/seed_0/predictions.csv), so significance.py can test it.
Falls back to majority voting if probability columns are missing. Nothing is tuned on
the test subjects: every seed is weighted equally.

    python trsp_stgcn/ensemble_seeds.py --run results_screen/s4_ntu_s1 \
        --out results_screen/s4_ntu_s1_ens5
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_loso import LABELS, NAMES, NUM_CLASSES, pooled_metrics  # noqa: E402


def read_seed(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: int(r["window_index"]))
    idx = np.array([int(r["window_index"]) for r in rows])
    subj = np.array([r["subject"] for r in rows])
    yt = np.array([int(r["y_true"]) for r in rows])
    yp = np.array([int(r["y_pred"]) for r in rows])
    cols = [f"p_{n}" for n in NAMES]
    probs = (np.array([[float(r[c]) for c in cols] for r in rows])
             if all(c in rows[0] for c in cols) else None)
    return idx, subj, yt, yp, probs


def group_scores(yt, yp, subj):
    out = {}
    for tag, m in (("all", np.ones(len(yt), bool)),
                   ("healthy", np.char.startswith(subj, "H")),
                   ("patients", np.char.startswith(subj, "P"))):
        pm = pooled_metrics(yt[m], yp[m])
        out[tag] = {"macro_f1": float(pm["macro_f1"]), "acc": float(pm["acc"])}
        if tag == "all":
            out["per_class_f1"] = {n: float(v["f1"]) for n, v in pm["per_class"].items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.run, "seed_*", "predictions.csv")))
    if not files:
        sys.exit(f"no seed_*/predictions.csv under {args.run}")
    seeds = [read_seed(f) for f in files]
    idx, subj, yt = seeds[0][0], seeds[0][1], seeds[0][2]
    for f, s in zip(files, seeds):
        if not (np.array_equal(s[0], idx) and np.array_equal(s[2], yt)):
            sys.exit(f"{f}: windows differ from {files[0]}")

    single = [group_scores(yt, s[3], subj) for s in seeds]
    if all(s[4] is not None for s in seeds):
        probs = np.mean([s[4] for s in seeds], axis=0)
        y_ens = probs.argmax(1)
        method = "mean probability"
    else:
        votes = sum(np.eye(NUM_CLASSES)[s[3]] for s in seeds)
        y_ens = votes.argmax(1)
        probs = votes / len(seeds)
        method = "majority vote"
    ens = group_scores(yt, y_ens, subj)

    seed_dir = os.path.join(args.out, "seed_0")
    os.makedirs(seed_dir, exist_ok=True)
    with open(os.path.join(seed_dir, "predictions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "window_index", "y_true", "y_pred"] + [f"p_{n}" for n in NAMES])
        for i in range(len(idx)):
            w.writerow([subj[i], idx[i], yt[i], y_ens[i]] + [f"{p:.6f}" for p in probs[i]])

    def ms(key, tag):
        v = [s[tag][key] for s in single]
        return float(np.mean(v)), float(np.std(v))

    summary = {"method": method, "n_seeds": len(seeds), "ensemble": ens,
               "single_seed_mean_std": {tag: {k: ms(k, tag) for k in ("macro_f1", "acc")}
                                        for tag in ("all", "healthy", "patients")},
               "single_seed_per_class_f1_mean": {
                   n: float(np.mean([s["per_class_f1"][n] for s in single])) for n in NAMES}}
    with open(os.path.join(args.out, "ensemble_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    lines = [f"# Seed ensemble ({method}, {len(seeds)} seeds) of {args.run}", "",
             "| Pooled | Ensemble | Single seed mean ± std |", "|---|---|---|"]
    for tag in ("all", "healthy", "patients"):
        m, s = summary["single_seed_mean_std"][tag]["macro_f1"]
        lines.append(f"| macro-F1 {tag} | {ens[tag]['macro_f1']:.3f} | {m:.3f} ± {s:.3f} |")
    m, s = summary["single_seed_mean_std"]["all"]["acc"]
    lines.append(f"| accuracy | {ens['all']['acc']:.3f} | {m:.3f} ± {s:.3f} |")
    lines += ["", "| Class F1 | Ensemble | Single seed mean |", "|---|---|---|"]
    for n in NAMES:
        lines.append(f"| {n} | {ens['per_class_f1'][n]:.3f} | "
                     f"{summary['single_seed_per_class_f1_mean'][n]:.3f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "ensemble_summary.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
