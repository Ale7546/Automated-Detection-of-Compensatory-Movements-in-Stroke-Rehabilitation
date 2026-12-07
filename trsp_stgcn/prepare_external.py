"""
prepare_external.py  --  build KIMORE / IRDS windows for external validation

    python trsp_stgcn/prepare_external.py irds   --root <IRDS folder>   --out data/external/irds
    python trsp_stgcn/prepare_external.py kimore --root <KIMORE folder> --out data/external/kimore
    python trsp_stgcn/prepare_external.py irds   --root <IRDS folder> --inspect   # check format only

Writes to --out:
    X_9d.npy        (N, 64, 25, 9) float32, same features as TRSP's X_9d.npy
    subjects.npy    (N,) subject id per window (prefixed IRDS_ / KIMORE_)
    windows.csv     one row per window: recording id, labels / scores, padded flag
    recordings.csv  one row per recording: frames, windows, labels / scores
    skipped.csv     files that were not used, with the reason
There is no y.npy: these datasets have no compensation labels (see
src/external_datasets.py for which labels exist and how to use them).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from external_datasets import (  # noqa: E402
    find_irds_files, read_irds_file, load_irds, load_kimore, read_kimore_joints,
    to_trsp_scale, drop_untracked_frames,
)
import glob  # noqa: E402


def inspect(dataset, root, n=3):
    files = (find_irds_files(root) if dataset == "irds" else
             sorted(glob.glob(os.path.join(root, "**", "JointPosition*.csv"), recursive=True)))
    print(f"{len(files)} skeleton files found under {root}")
    for f in files[:n]:
        print(f"\n== {f}")
        with open(f, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i == 3:
                    break
                print("   ", line.rstrip()[:200])
        try:
            seq = read_irds_file(f) if dataset == "irds" else read_kimore_joints(f)
            seq = drop_untracked_frames(seq)
            s = to_trsp_scale(seq)
            print(f"   parsed {seq.shape}; head-spinebase (TRSP scale) "
                  f"{(s[:, 3] - s[:, 0]).mean(0).round(2)}; "
                  f"shoulderR-shoulderL {(s[:, 8] - s[:, 4]).mean(0).round(2)}")
            print("   expect roughly head-spinebase [0, +1.6, 0] and shoulders [+1, 0, 0] like TRSP")
        except ValueError as e:
            print("   PARSE ERROR:", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["irds", "kimore"])
    ap.add_argument("--root", required=True, help="extracted dataset folder")
    ap.add_argument("--out", help="output folder (default data/external/<dataset>)")
    ap.add_argument("--short", choices=["pad", "skip"], default="pad",
                    help="recordings shorter than 64 frames: edge-pad (default) or skip")
    ap.add_argument("--inspect", action="store_true", help="print format checks only")
    args = ap.parse_args()

    if args.inspect:
        inspect(args.dataset, args.root)
        return

    out = args.out or os.path.join("data", "external", args.dataset)
    os.makedirs(out, exist_ok=True)
    load = load_irds if args.dataset == "irds" else load_kimore
    X, wmeta, rmeta, skipped = load(args.root, short=args.short)

    np.save(os.path.join(out, "X_9d.npy"), X)
    np.save(os.path.join(out, "subjects.npy"), np.array(wmeta["subject"].tolist(), dtype=str))
    wmeta.to_csv(os.path.join(out, "windows.csv"), index=False)
    rmeta.to_csv(os.path.join(out, "recordings.csv"), index=False)
    pd.DataFrame(skipped, columns=["file", "reason"]).to_csv(
        os.path.join(out, "skipped.csv"), index=False)

    print(f"{args.dataset}: {len(rmeta)} recordings, {X.shape[0]} windows, "
          f"{rmeta['subject'].nunique()} subjects, {len(skipped)} skipped -> {out}")
    print(f"  padded windows (recording < 64 frames): {int(wmeta['padded'].sum())}")
    print(f"  NaN in X: {int(np.isnan(X).sum())}")
    if args.dataset == "irds":
        print(rmeta.groupby(["group", "correct_label"]).size().rename("recordings").to_string())
    else:
        print(rmeta.groupby("group").agg(subjects=("subject", "nunique"),
                                         recordings=("rec_id", "size"),
                                         TS_mean=("TS", "mean")).to_string())


if __name__ == "__main__":
    main()
