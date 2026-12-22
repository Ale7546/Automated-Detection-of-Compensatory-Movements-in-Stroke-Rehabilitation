"""
train_final.py  --  train the final model on ALL TRSP subjects and save its weights

run_loso.py only saves predictions, because each of its models is missing one
subject. External validation (eval_external.py) needs saved models trained on
all 19 subjects. This script trains one per seed; eval_external.py averages
their probabilities, so together they act as one final model.

    python trsp_stgcn/train_final.py --config trsp_stgcn/configs/s4_ntu_s1.json \\
        --pretrained <msgcn_ntu60.pt> --data-dir <processed> \\
        --loso-summary <results>/s4_ntu_s1/summary.json --out final_model

Training length: with every subject in the training set there is nobody left to
pick a checkpoint on. The number of epochs is therefore fixed beforehand to the
median epoch the LOSO folds selected on their validation subjects (all seeds,
read from --loso-summary). The learning-rate schedule stays the one of the full
config. No KIMORE or IRDS data is involved in this choice.

Writes to --out/<config name>/: seed_<s>.pt (weights + config + epoch),
seed_<s>.json (training-set fit) and train_info.json. Finished seeds are
skipped, so an interrupted run continues with the same command.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_loso import (DEFAULTS, NAMES, env_info, fold_seed, load_data,  # noqa: E402
                      pooled_metrics, train_fold)

FINAL_FOLD = 999   # fold index for the seed formula; LOSO folds use 0-18


def epochs_from_loso(summary, name, min_seeds):
    """Median selected epoch over all LOSO folds in a run_loso summary.json."""
    if summary["name"] != name:
        raise ValueError(f"LOSO summary is for {summary['name']!r}, config is {name!r}")
    if summary["n_seeds"] < min_seeds:
        raise ValueError(f"LOSO summary has {summary['n_seeds']} finished seed(s), need "
                         f"{min_seeds}. Wait for the LOSO run to finish.")
    if summary["model_selection"] != "val":
        raise ValueError("LOSO epochs must come from validation subjects "
                         f"(model_selection is {summary['model_selection']!r})")
    ep = [e for s in summary["per_seed"] for e in s["selected_epochs"].values()]
    return int(round(float(np.median(ep)))), ep


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data", "processed"))
    ap.add_argument("--out", default="final_model")
    ap.add_argument("--pretrained", help="override the config's pretrained weights path")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--loso-summary", help="summary.json of the finished LOSO run")
    ap.add_argument("--min-loso-seeds", type=int, default=5)
    ap.add_argument("--stop-epoch", type=int,
                    help="fixed number of epochs instead of --loso-summary (smoke tests)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = {**DEFAULTS, **json.load(fh)}
    if cfg["val_bias_tuning"]:
        sys.exit("val_bias_tuning needs validation subjects; the final model has none.")
    if args.pretrained:
        cfg["pretrained"] = args.pretrained
    if cfg["pretrained"] and not os.path.exists(cfg["pretrained"]):
        sys.exit(f"Pretrained weights not found: {cfg['pretrained']} (run pretrain_ntu.py)")

    loso_epochs = None
    if args.stop_epoch:
        stop = args.stop_epoch
    elif args.loso_summary:
        with open(args.loso_summary, encoding="utf-8") as fh:
            summary = json.load(fh)
        try:
            stop, loso_epochs = epochs_from_loso(summary, cfg["name"], args.min_loso_seeds)
        except ValueError as e:
            sys.exit(str(e))
    else:
        sys.exit("Give --loso-summary (or --stop-epoch for a smoke test).")
    if stop > cfg["epochs"]:
        sys.exit(f"stop epoch {stop} is beyond the config's {cfg['epochs']} epochs")
    cfg["model_selection"] = "last"
    cfg["seeds"] = args.seeds

    X, y, s = load_data(args.data_dir, cfg["features"], cfg)
    subjects = sorted(set(s.tolist()))
    device = torch.device(args.device)
    out = os.path.join(args.out, cfg["name"])
    os.makedirs(out, exist_ok=True)
    info = {"config": cfg, "stop_epoch": stop, "loso_selected_epochs": loso_epochs,
            "subjects": subjects, "n_windows": len(y),
            "class_counts": np.bincount(y, minlength=len(NAMES)).tolist(),
            "pretrained_sha256": sha256(cfg["pretrained"]) if cfg["pretrained"] else None}

    # Seeds trained under different settings must never be averaged together.
    info_path = os.path.join(out, "train_info.json")
    if os.path.exists(info_path):
        with open(info_path) as fh:
            old = json.load(fh)
        strip = lambda d: {**{k: v for k, v in d.items() if k != "env"},
                           "config": {k: v for k, v in d["config"].items()
                                      if k not in ("seeds", "pretrained")}}
        if strip(old) != strip(info):
            sys.exit(f"{out} holds a final model with other settings or data. "
                     "Use a new --out folder.")
    with open(info_path, "w") as fh:
        json.dump({**info, "env": env_info()}, fh, indent=2)
    print(f"[{cfg['name']}] final model: {len(y)} windows, {len(subjects)} subjects, "
          f"{stop} epochs, seeds={args.seeds}, device={device}")

    for seed in args.seeds:
        path = os.path.join(out, f"seed_{seed}.pt")
        if os.path.exists(path):
            print(f"  seed {seed}: done, skipping")
            continue

        def save(model):
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"model": state, "config": cfg, "seed": seed, "epoch": stop,
                        "classes": NAMES}, path + ".tmp")

        t = time.time()
        probs, y_pred, _, _ = train_fold(X, y, X, y, cfg, device, fold_seed(seed, FINAL_FOLD),
                                         stop_epoch=stop, on_trained=save)
        m = pooled_metrics(y, y_pred)
        with open(os.path.join(out, f"seed_{seed}.json"), "w") as fh:
            json.dump({"note": "fit on the TRAINING data, not a test result",
                       "train_acc": float(m["acc"]), "train_macro_f1": float(m["macro_f1"])},
                      fh, indent=2)
        os.replace(path + ".tmp", path)     # only complete seeds get the final name
        print(f"  seed {seed}: saved {path} (training-set F1 {m['macro_f1']:.3f}, "
              f"not a test result; {time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
