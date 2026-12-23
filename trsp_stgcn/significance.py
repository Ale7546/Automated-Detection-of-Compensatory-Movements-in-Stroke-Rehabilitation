"""Paired significance tests between LOSO runs and the RBF-SVM baseline.

Every comparison is paired by test subject (19 LOSO folds), because windows from
the same subject are not independent.

Tests (for each pair A vs B):
  1. Wilcoxon signed-rank on per-subject macro-F1 (A averaged over its seeds),
     for all subjects, healthy only (H*) and patients only (P*).
  2. Subject-level paired bootstrap of the POOLED macro-F1 difference: resample
     the 19 subjects with replacement, pool their windows, recompute macro-F1
     for A (mean over seeds) and B. Gives a 95% CI and a one-sided p = P(diff <= 0).
  Holm correction is applied across the comparisons for each test.

Inputs:
  --run NAME=DIR   a run_loso.py output dir with seed_*/predictions.csv (repeatable)
  --data-dir       processed TRSP data (X_6d.npy, y.npy, subjects.npy) to compute the
                   RBF-SVM 6d LOSO predictions (CPU only, about a minute), or
  --svm-pred       a saved y_pred.npy from run_baselines.py (svm_6d) instead.

Example:
  python trsp_stgcn/significance.py --data-dir ws/data/processed \
      --run s4=results_screen/s4_ntu_s1 --run s1=results_screen/s1_mstream \
      --out results_significance
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_loso import LABELS, NUM_CLASSES, load_data  # noqa: E402

K = NUM_CLASSES


def subject_f1(y_true, y_pred):
    # same definition as run_loso.fold_row (macro over classes present)
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def f1_from_conf(c):
    """Macro-F1 over all classes from confusion counts c[..., true, pred]."""
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    fp = c.sum(-2) - tp
    fn = c.sum(-1) - tp
    denom = 2 * tp + fp + fn
    f = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return f.mean(-1)


class Run:
    """Predictions of one method: y_pred[seed] aligned to the window order of y."""

    def __init__(self, name, y, s, preds):
        self.name, self.y, self.s = name, y, s
        self.preds = preds                       # list of (N,) arrays, one per seed
        self.subjects = sorted(set(s.tolist()))

    def conf_by_subject(self):
        """(seeds, subjects, K, K) confusion counts."""
        out = np.zeros((len(self.preds), len(self.subjects), K, K), dtype=np.int64)
        for i, yp in enumerate(self.preds):
            for j, u in enumerate(self.subjects):
                m = self.s == u
                np.add.at(out[i, j], (self.y[m], yp[m]), 1)
        return out

    def per_subject_f1(self):
        """Mean over seeds of each subject's macro-F1."""
        return np.array([np.mean([subject_f1(self.y[self.s == u], yp[self.s == u])
                                  for yp in self.preds]) for u in self.subjects])


def load_run(name, run_dir, y, s):
    files = sorted(glob.glob(os.path.join(run_dir, "seed_*", "predictions.csv")))
    if not files:
        sys.exit(f"{name}: no seed_*/predictions.csv under {run_dir}")
    preds = []
    for fpath in files:
        yp = np.full(len(y), -1, dtype=np.int64)
        with open(fpath) as fh:
            for row in csv.DictReader(fh):
                i = int(row["window_index"])
                if int(row["y_true"]) != y[i] or row["subject"] != s[i]:
                    sys.exit(f"{fpath}: window {i} does not match the data in --data-dir")
                yp[i] = int(row["y_pred"])
        if (yp < 0).any():
            print(f"  {fpath}: {(yp < 0).sum()} windows missing, seed skipped")
            continue
        preds.append(yp)
    print(f"{name}: {len(preds)} complete seeds from {run_dir}")
    return Run(name, y, s, preds)


def svm_run(X, y, s):
    from src.baselines import SVMBaseline
    yp = np.empty_like(y)
    for u in sorted(set(s.tolist())):
        te = s == u
        m = SVMBaseline()
        m.fit(X[~te], y[~te])
        yp[te] = m.predict(X[te])
    return yp


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def wilcox(a, b):
    d = a - b
    if np.allclose(d, 0):
        return float("nan"), 1.0
    st = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(st.statistic), float(st.pvalue)


def compare(A, B, n_boot, rng):
    subj = np.array(A.subjects)
    healthy = np.char.startswith(subj, "H")
    fa, fb = A.per_subject_f1(), B.per_subject_f1()
    res = {"pair": f"{A.name} vs {B.name}", "n_seeds_A": len(A.preds),
           "n_seeds_B": len(B.preds)}
    for tag, m in (("all", np.ones_like(healthy)), ("healthy", healthy),
                   ("patients", ~healthy)):
        stat, p = wilcox(fa[m], fb[m])
        res[f"wilcoxon_{tag}"] = {
            "n": int(m.sum()), "mean_A": float(fa[m].mean()), "mean_B": float(fb[m].mean()),
            "median_diff": float(np.median(fa[m] - fb[m])),
            "A_better": int((fa[m] > fb[m]).sum()), "B_better": int((fa[m] < fb[m]).sum()),
            "ties": int(np.isclose(fa[m], fb[m]).sum()), "W": stat, "p": p}

    ca, cb = A.conf_by_subject(), B.conf_by_subject()       # (S, n, K, K)
    pooled_a = f1_from_conf(ca.sum(1)).mean()
    pooled_b = f1_from_conf(cb.sum(1)).mean()
    n = len(subj)
    idx = rng.randint(0, n, size=(n_boot, n))
    counts = np.stack([np.bincount(r, minlength=n) for r in idx])      # (B, n)
    ba = f1_from_conf(np.einsum("bn,snij->bsij", counts, ca)).mean(1)
    bb = f1_from_conf(np.einsum("bn,snij->bsij", counts, cb)).mean(1)
    d = ba - bb
    res["bootstrap_pooled"] = {
        "pooled_A": float(pooled_a), "pooled_B": float(pooled_b),
        "diff": float(pooled_a - pooled_b),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "p_one_sided": float((d <= 0).mean()), "n_boot": n_boot}
    return res, fa, fb


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--svm-pred", help="saved svm_6d y_pred.npy (skips refitting)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_significance")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X6, y, s = load_data(args.data_dir, "6d")
    runs = [load_run(*r.split("=", 1), y, s) for r in args.run]
    if args.svm_pred:
        svm_pred = np.load(args.svm_pred).astype(np.int64)
    else:
        print("fitting RBF-SVM 6d, 19 LOSO folds (CPU)...")
        svm_pred = svm_run(X6, y, s)
        np.save(os.path.join(args.out, "svm_6d_y_pred.npy"), svm_pred)
    svm = Run("SVM", y, s, [svm_pred])
    print(f"SVM pooled macro-F1 {f1_from_conf(svm.conf_by_subject().sum(1))[0]:.3f}")

    pairs = [(r, svm) for r in runs] + [(runs[i], runs[j]) for i in range(len(runs))
                                        for j in range(i + 1, len(runs))]
    rng = np.random.RandomState(args.seed)
    results, per_subj = [], {"subject": svm.subjects, "SVM": svm.per_subject_f1()}
    for A, B in pairs:
        r, fa, _ = compare(A, B, args.n_boot, rng)
        per_subj[A.name] = fa
        results.append(r)

    for tag in ("all", "healthy", "patients"):
        for r, p in zip(results, holm([r[f"wilcoxon_{tag}"]["p"] for r in results])):
            r[f"wilcoxon_{tag}"]["p_holm"] = p
    for r, p in zip(results, holm([r["bootstrap_pooled"]["p_one_sided"] for r in results])):
        r["bootstrap_pooled"]["p_holm"] = p

    with open(os.path.join(args.out, "significance.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    names = ["SVM"] + [r.name for r in runs]
    with open(os.path.join(args.out, "per_subject_f1.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject"] + names)
        for i, u in enumerate(svm.subjects):
            w.writerow([u] + [f"{per_subj[n][i]:.4f}" for n in names])

    lines = ["# Paired significance tests (by subject, 19 LOSO folds)", "",
             "Per-subject macro-F1 averaged over seeds; Wilcoxon signed-rank, two-sided; "
             "Holm-corrected across comparisons.", "",
             "| Comparison | Subjects | Mean A | Mean B | A better / B better | p | p (Holm) |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        for tag in ("all", "healthy", "patients"):
            w_ = r[f"wilcoxon_{tag}"]
            lines.append(f"| {r['pair']} | {tag} ({w_['n']}) | {w_['mean_A']:.3f} | "
                         f"{w_['mean_B']:.3f} | {w_['A_better']} / {w_['B_better']} | "
                         f"{w_['p']:.4f} | {w_['p_holm']:.4f} |")
    lines += ["", "Pooled macro-F1, subject-level paired bootstrap "
              f"({args.n_boot} resamples), one-sided p = P(diff <= 0):", "",
              "| Comparison | Pooled A | Pooled B | Diff | 95% CI | p | p (Holm) |",
              "|---|---|---|---|---|---|---|"]
    for r in results:
        b = r["bootstrap_pooled"]
        lines.append(f"| {r['pair']} | {b['pooled_A']:.3f} | {b['pooled_B']:.3f} | "
                     f"{b['diff']:+.3f} | [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] | "
                     f"{b['p_one_sided']:.4f} | {b['p_holm']:.4f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "significance.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
