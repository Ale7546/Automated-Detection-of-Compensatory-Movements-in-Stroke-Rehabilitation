"""
eval_external.py  --  external validation of the final TRSP model on KIMORE / IRDS

    python trsp_stgcn/eval_external.py --model-dir final_model/s4_ntu_s1 \\
        --kimore data/external/kimore --irds data/external/irds --out external_results

--model-dir is what train_final.py wrote; --kimore / --irds are what
prepare_external.py wrote (either can be left out). Every saved seed is run and
their class probabilities are averaged. Nothing is trained or tuned here.

The tests, and the reasons for them, are in src/external_stats.py.

Writes to --out:
    summary.md                   the results in tables
    tests.csv                    every test: estimate, 95% CI, p, range over single seeds,
                                 and the same test for plain movement speed
    class_shares.csv             predicted class shares, to spot a collapsed model
    kimore_recordings.csv        score and class probabilities per recording
    kimore_subject_exercise.csv  the same per person and exercise (repeat takes averaged)
    irds_recordings.csv          per repetition
The per-person files are derived from KIMORE: don't commit them to the repo.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_loso import NAMES, build_model                      # noqa: E402
from src.external_stats import (analyse_irds, analyse_kimore,  # noqa: E402
                                holm, kimore_movement_check, kimore_subject_table)
from src.msgcn import prepare_positions                      # noqa: E402

P_COLS = [f"p_{n}" for n in NAMES]


def load_models(model_dir, device, seeds=None):
    paths = {int(re.search(r"seed_(\d+)\.pt$", p).group(1)): p
             for p in glob.glob(os.path.join(model_dir, "seed_*.pt"))}
    with open(os.path.join(model_dir, "train_info.json")) as fh:
        expected = seeds or json.load(fh)["config"]["seeds"]
    missing = sorted(set(expected) - set(paths))
    if missing:
        sys.exit(f"{model_dir}: seed(s) {missing} not trained yet. Finish train_final.py first.")
    models, cfg = {}, None
    for s in sorted(expected):
        ck = torch.load(paths[s], map_location="cpu", weights_only=True)
        if ck["config"]["model"] != "msgcn":
            sys.exit("eval_external.py supports msgcn models only")
        cfg = ck["config"]
        m = build_model({**cfg, "pretrained": None}, 3)
        m.load_state_dict(ck["model"])
        models[s] = m.to(device).eval()
    return models, cfg


@torch.no_grad()
def predict_windows(models, P, device, batch_size=256):
    """P: prepared positions (N, T, V, 3). Returns (seeds, N, classes) probabilities."""
    out = {s: [] for s in models}
    for i in range(0, len(P), batch_size):
        x = torch.from_numpy(P[i:i + batch_size]).permute(0, 3, 1, 2).to(device)
        for s, m in models.items():
            out[s].append(torch.softmax(m(x).float(), 1).cpu().numpy())
    return np.stack([np.concatenate(out[s]) for s in models])


def movement_speed(P):
    """Mean joint speed per window (spine lengths per frame): a no-model reference."""
    return np.linalg.norm(np.diff(P, axis=1), axis=-1).mean(axis=(1, 2))


def score_dataset(folder, models, cfg, device):
    """Window predictions -> one row per recording."""
    X = np.load(os.path.join(folder, "X_9d.npy"), mmap_mode="r")
    win = pd.read_csv(os.path.join(folder, "windows.csv"))
    rec = pd.read_csv(os.path.join(folder, "recordings.csv"))
    if len(X) != len(win):
        sys.exit(f"{folder}: X_9d.npy and windows.csv differ in length; run prepare_external.py again")
    P = prepare_positions(X[..., :3], cfg["scale_norm"], cfg["view_align"])
    probs = predict_windows(models, P, device)
    if not np.isfinite(probs).all():
        sys.exit(f"{folder}: the model returned NaN")
    mean = probs.mean(axis=0)

    w = pd.DataFrame(mean, columns=P_COLS)
    w["score"] = 1 - mean[:, 0]
    for k, s in enumerate(models):
        w[f"score_seed{s}"] = 1 - probs[k, :, 0]
    w["speed"] = movement_speed(P)
    w["rec_id"] = win["rec_id"].to_numpy()
    agg = w.groupby("rec_id").mean()
    agg["padded"] = win.groupby("rec_id")["padded"].any()
    rec = rec.merge(agg, left_on="rec_id", right_index=True, how="inner", validate="1:1")
    shares = np.bincount(mean.argmax(1), minlength=len(NAMES)) / len(mean)
    return rec, shares


def run_tests(analyse, table, seed_cols, n_boot):
    """Main tests plus the spread over single seeds and the speed reference."""
    rows = analyse(table, "score", n_boot=n_boot)
    # estimates only, so a tiny bootstrap is enough here
    kw = {"n_boot": 2, **({"n_perm": 2} if analyse is analyse_irds else {})}
    singles = [analyse(table, c, **kw) for c in seed_cols]
    speed = analyse(table, "speed", **kw)
    for i, r in enumerate(rows):
        v = [s[i]["estimate"] for s in singles]
        r["seed_min"], r["seed_max"] = np.min(v), np.max(v)
        r["speed_only"] = speed[i]["estimate"]
    return rows


# ── Report ────────────────────────────────────────────────────────────────────
def fmt(v, d=2):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def fmt_p(p):
    return "–" if np.isnan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def verdict(r):
    if np.isnan(r.estimate):
        return "no result"
    right = r.estimate < 0 if r.expected == "< 0" else r.estimate > 0.5
    if r.p_holm < 0.05:
        return "supported" if right else "significant in the WRONG direction"
    return "not shown (right direction)" if right else "not shown"


def write_summary(path, tests, shares, moves, ex_means, info, n_seeds):
    L = ["# External validation of the final TRSP model", "",
         f"Model `{info['config']['name']}`, trained on all {len(info['subjects'])} TRSP subjects for "
         f"{info['stop_epoch']} epochs, {n_seeds} seed(s) averaged. No external data was used for "
         "training or tuning. Score = 1 − P(Correct), averaged over a recording.", "",
         "## Primary tests (fixed before the model was run)", "",
         "| | Test | n | Measure | Expected | Result [95% CI] | p (Holm) | Single seeds | Speed only | Verdict |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in tests[tests.role == "primary"].itertuples():
        L.append(f"| {r.id} | {r.test} | {r.n} | {r.measure} | {r.expected} | {fmt(r.estimate)} "
                 f"[{fmt(r.ci_low)}, {fmt(r.ci_high)}] | {fmt_p(r.p_holm)} | {fmt(r.seed_min)} to "
                 f"{fmt(r.seed_max)} | {fmt(r.speed_only)} | {verdict(r)} |")
    L += ["", "\"Speed only\" is the same test with mean joint speed instead of the model. If it does "
          "as well as the model, the model's score may just reflect slower or faster movement.", "",
          "## Predicted classes per window", "",
          "| Data | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
    for name, v in shares.items():
        L.append(f"| {name} | " + " | ".join(f"{100 * x:.1f}%" for x in v) + " |")
    for name, v in shares.items():
        if name != "TRSP (true labels)" and max(v) > 0.95:
            L += ["", f"**Warning:** {100 * max(v):.0f}% of {name} windows got one class. The model "
                  "has probably not transferred, so read the tests with care."]
    if moves:
        L += ["", "## Does the model recognise the movement itself? (KIMORE)", "",
              "| Check | People | Matching exercise | Es1 | People with a higher value | p |",
              "|---|---|---|---|---|---|"]
        for m in moves:
            L.append(f"| {m['check']} | {m['n']} | {fmt(m['mean_matching'])} | {fmt(m['mean_Es1'])} | "
                     f"{100 * m['share_of_people_higher']:.0f}% | {fmt_p(m['p_wilcoxon'])} |")
    if ex_means is not None:
        L += ["", "Mean class probability per exercise, healthy subjects:", "",
              "| Exercise | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
        for name, r in ex_means.iterrows():
            L.append(f"| {name} | " + " | ".join(fmt(r[c]) for c in P_COLS) + " |")
    L += ["", "## Secondary tests (exploratory, p not corrected)", "",
          "| Dataset | Test | n | Measure | Expected | Result [95% CI] | p | Speed only |",
          "|---|---|---|---|---|---|---|---|"]
    for r in tests[tests.role == "secondary"].itertuples():
        L.append(f"| {r.dataset} | {r.test} | {r.n} | {r.measure} | {r.expected} | {fmt(r.estimate)} "
                 f"[{fmt(r.ci_low)}, {fmt(r.ci_high)}] | {fmt_p(r.p)} | {fmt(r.speed_only)} |")
    L += ["", "## Limits to state in the paper", "",
          "- Neither dataset has compensation labels. This tests whether the score agrees with "
          "clinical judgement, not whether the four classes are right.",
          "- KIMORE has 10 stroke patients, and IRDS doesn't say which 5 patients had a stroke.",
          "- KIMORE's all-subject correlation partly reflects the gap between patients and healthy "
          "people; the patients-only rows show what is left without it.",
          "- Body proportions differ from TRSP (spine is 1.67 shoulder widths in KIMORE, 1.43 in IRDS, "
          "1.16 in TRSP) and the exercises differ, so a weak result may be a data shift.",
          ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--kimore", help="prepare_external.py output for KIMORE")
    ap.add_argument("--irds", help="prepare_external.py output for IRDS")
    ap.add_argument("--out", default="external_results")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: all seeds of the final model")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not (args.kimore or args.irds):
        sys.exit("Give --kimore and/or --irds.")

    device = torch.device(args.device)
    models, cfg = load_models(args.model_dir, device, args.seeds)
    with open(os.path.join(args.model_dir, "train_info.json")) as fh:
        info = json.load(fh)
    seed_cols = [f"score_seed{s}" for s in models]
    os.makedirs(args.out, exist_ok=True)

    counts = np.array(info["class_counts"], float)
    shares = {"TRSP (true labels)": counts / counts.sum()}
    rows, moves, ex_means = [], [], None
    if args.kimore:
        rec, shares["KIMORE"] = score_dataset(args.kimore, models, cfg, device)
        tab = kimore_subject_table(rec, ["score", "speed", *P_COLS, *seed_cols])
        rec.to_csv(os.path.join(args.out, "kimore_recordings.csv"), index=False)
        tab.to_csv(os.path.join(args.out, "kimore_subject_exercise.csv"), index=False)
        rows += run_tests(analyse_kimore, tab, seed_cols, args.n_boot)
        moves = kimore_movement_check(tab)
        h = tab[tab.patient == 0]
        ex_means = h.groupby("exercise_name", sort=False)[P_COLS].mean()
    if args.irds:
        rec, shares["IRDS"] = score_dataset(args.irds, models, cfg, device)
        rec.to_csv(os.path.join(args.out, "irds_recordings.csv"), index=False)
        rows += run_tests(analyse_irds, rec, seed_cols, args.n_boot)

    tests = pd.DataFrame(rows)
    tests["p_holm"] = np.nan
    prim = tests.role == "primary"
    tests.loc[prim, "p_holm"] = holm(tests.loc[prim, "p"].to_numpy())
    tests.to_csv(os.path.join(args.out, "tests.csv"), index=False)
    pd.DataFrame(shares, index=NAMES).T.to_csv(os.path.join(args.out, "class_shares.csv"))
    path = os.path.join(args.out, "summary.md")
    write_summary(path, tests, shares, moves, ex_means, info, len(models))
    print(f"wrote {path}")
    for r in tests[prim].itertuples():
        print(f"  {r.id} {r.test}: {r.measure} {fmt(r.estimate)} "
              f"[{fmt(r.ci_low)}, {fmt(r.ci_high)}], Holm p {fmt_p(r.p_holm)} -> {verdict(r)}")


if __name__ == "__main__":
    main()
