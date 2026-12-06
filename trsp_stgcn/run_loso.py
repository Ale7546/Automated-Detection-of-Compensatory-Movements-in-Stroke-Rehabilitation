"""
run_loso.py  --  Reproducible leave-one-subject-out (LOSO) experiments on TRSP.

One config file describes one model variant (features, loss, attention,
augmentation, optimiser). The script trains that variant once per held-out
subject, for every seed in the config, and writes everything a paper needs:

    results/<name>/
        config.json                      exact config used (after CLI overrides)
        env.json                         torch / numpy / sklearn / CUDA versions
        seed_<s>/folds/<subject>.npz     per-fold predictions, probabilities,
                                         attention weights (if any)
        seed_<s>/predictions.csv         every test window: subject, true, pred, probs
        seed_<s>/fold_metrics.csv        acc + macro-F1 + per-class F1 per subject
        seed_<s>/per_class.csv           pooled precision / recall / F1 / support
        seed_<s>/confusion.csv           pooled confusion matrix (counts)
        summary.json / summary.md        mean +/- std across seeds
        confusion_all_seeds.csv/.png     confusion summed over seeds (+ row-normalised plot)

Usage (from the repo root):
    python trsp_stgcn/run_loso.py --config trsp_stgcn/configs/v5_attention.json
    # quick smoke test: 2 epochs, 2 subjects, 1 seed
    python trsp_stgcn/run_loso.py --config trsp_stgcn/configs/v5_attention.json \
        --epochs 2 --subjects H01 P01 --seeds 0 --out results_smoke

By default each fold picks its checkpoint on two held-out *training* subjects
(one healthy, one patient); the test subject is only used for the final score.

A finished fold is skipped on re-run, so an interrupted run can simply be
started again with the same command.
"""

import argparse
import csv
import json
import os
import platform
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from src.augment import augment_minority_classes  # noqa: E402
from src.dataset import RehabDataset               # noqa: E402
from src.stgcn import STGCN                        # noqa: E402
from src.utils import CLASS_NAMES                  # noqa: E402

NUM_CLASSES = len(CLASS_NAMES)
LABELS = list(range(NUM_CLASSES))
NAMES = [CLASS_NAMES[i] for i in LABELS]

DEFAULTS = {
    "name": "unnamed",
    "features": "9d",            # "6d" (pos+bone) or "9d" (pos+bone+velocity)
    "use_attention": True,
    "loss": "focal",             # "focal" or "weighted_ce"
    "focal_gamma": 2.0,
    "focal_legacy": False,       # True = original (buggy) focal loss from the draft
    "class_weights": [1.0, 11.0, 6.8, 12.7],
    "balanced_sampler": True,    # WeightedRandomSampler on inverse class frequency
    "augment": False,            # minority-class augmentation (V6)
    "augment_copies": 2,
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.3,
    "grad_clip": 1.0,
    "eta_min": 1e-5,
    # "val": hold out `val_subjects` training subjects as a validation set,
    #   check validation macro-F1 every `eval_every` epochs, keep the best
    #   checkpoint. The test subject is never seen before the final evaluation.
    # "last": evaluate the final-epoch model (no test data used for selection).
    # "test_f1_legacy": original draft protocol -- check test-fold macro-F1 every
    #   `eval_every` epochs and keep the best. Uses the test subject for model
    #   selection, so it is optimistic; kept only to reproduce the draft numbers.
    "model_selection": "val",
    "val_subjects": 2,           # one healthy (H*) + one patient (P*) when possible
    "eval_every": 5,
    "seeds": [0, 1, 2, 3, 4],
}


# ── Reproducibility ───────────────────────────────────────────────────────────
def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def fold_seed(seed: int, fold_idx: int) -> int:
    # Each (seed, fold) pair gets its own fixed seed, so any single fold can be
    # re-run on its own and give the same result as inside the full loop.
    return seed * 1000 + fold_idx


def env_info():
    import sklearn
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


# ── Loss / sampler ────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, legacy=False):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.legacy = legacy

    def forward(self, logits, targets):
        if self.legacy:  # original draft implementation, kept only to reproduce it
            ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
            return (((1 - torch.exp(-ce)) ** self.gamma) * ce).mean()
        # pt must come from the *unweighted* CE. The original scripts computed
        # pt = exp(-weighted_ce) = p_t ** w_t, which for minority classes
        # (w up to 12.7) drives pt towards 0 and turns the focal term off.
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = (1 - pt) ** self.gamma * ce
        if self.weight is not None:
            w = self.weight[targets]
            return (w * loss).sum() / w.sum()
        return loss.mean()


def make_loader(X, y, cfg, generator):
    ds = RehabDataset(X, y)
    if cfg["balanced_sampler"]:
        counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
        counts[counts == 0] = 1.0
        w = 1.0 / counts[y]
        sampler = WeightedRandomSampler(torch.DoubleTensor(w), num_samples=len(y),
                                        replacement=True, generator=generator)
        return DataLoader(ds, batch_size=cfg["batch_size"], sampler=sampler)
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                      generator=generator)


# ── Train + evaluate one fold ─────────────────────────────────────────────────
@torch.no_grad()
def predict(model, loader, device, with_attention):
    model.eval()
    probs, a1s, a2s = [], [], []
    for X_b, _ in loader:
        X_b = X_b.to(device)
        if with_attention:
            logits, a1, a2 = model.forward_with_attention(X_b)
            a1s.append(a1.cpu().numpy())
            a2s.append(a2.cpu().numpy())
        else:
            logits = model(X_b)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(probs)
    attn = (np.concatenate(a1s), np.concatenate(a2s)) if with_attention else (None, None)
    return probs, attn


def pick_val_subjects(train_subjects, n, seed):
    """Deterministic validation subjects for one fold, balanced across H/P."""
    rng = np.random.RandomState(seed)
    groups = [sorted(x for x in train_subjects if x.startswith(p)) for p in ("P", "H")]
    groups = [g for g in groups if g] or [sorted(train_subjects)]
    picked = []
    i = 0
    while len(picked) < n and any(groups):
        g = groups[i % len(groups)]
        if g:
            picked.append(g.pop(rng.randint(len(g))))
        i += 1
    return picked


def train_fold(X_tr, y_tr, X_te, y_te, cfg, device, seed, X_val=None, y_val=None):
    set_seed(seed)
    if cfg["augment"]:
        X_tr, y_tr = augment_minority_classes(X_tr, y_tr, minority_classes=(1, 2, 3),
                                              copies=cfg["augment_copies"])
    g = torch.Generator().manual_seed(seed)
    train_loader = make_loader(X_tr, y_tr, cfg, g)
    test_loader = DataLoader(RehabDataset(X_te, y_te), batch_size=cfg["batch_size"],
                             shuffle=False)

    model = STGCN(in_channels=X_tr.shape[-1], num_classes=NUM_CLASSES,
                  dropout=cfg["dropout"], use_attention=cfg["use_attention"]).to(device)
    w = torch.tensor(cfg["class_weights"], dtype=torch.float32, device=device)
    criterion = (FocalLoss(cfg["focal_gamma"], w, cfg["focal_legacy"]) if cfg["loss"] == "focal"
                 else nn.CrossEntropyLoss(weight=w))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"],
                                                       eta_min=cfg["eta_min"])

    sel = cfg["model_selection"]
    if sel == "val":
        sel_loader, sel_y = DataLoader(RehabDataset(X_val, y_val),
                                       batch_size=cfg["batch_size"], shuffle=False), y_val
    elif sel == "test_f1_legacy":
        sel_loader, sel_y = test_loader, y_te
    best_f1, best_state, best_epoch = -1.0, None, cfg["epochs"]
    for epoch in range(cfg["epochs"]):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            opt.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            if cfg["grad_clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
        sched.step()
        if sel != "last" and ((epoch + 1) % cfg["eval_every"] == 0
                              or epoch == 0 or epoch + 1 == cfg["epochs"]):
            p, _ = predict(model, sel_loader, device, False)
            f1 = f1_score(sel_y, p.argmax(1), labels=LABELS, average="macro",
                          zero_division=0)
            if f1 > best_f1:
                best_f1, best_epoch = f1, epoch + 1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if sel != "last" and best_state is not None:
        model.load_state_dict(best_state)

    probs, (a1, a2) = predict(model, test_loader, device, cfg["use_attention"])
    return probs, a1, a2, best_epoch


# ── Metrics helpers ───────────────────────────────────────────────────────────
def fold_row(subject, y_true, y_pred):
    f1_per = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    row = {"subject": subject, "n": len(y_true),
           "acc": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0)}
    for name, v in zip(NAMES, f1_per):
        row[f"f1_{name}"] = v
    return row


def pooled_metrics(y_true, y_pred):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS,
                                                 zero_division=0)
    return {
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro",
                             zero_division=0),
        "per_class": {n: {"precision": p[i], "recall": r[i], "f1": f[i],
                          "support": int(s[i])} for i, n in enumerate(NAMES)},
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS),
    }


def write_csv(path, rows, fieldnames=None):
    fieldnames = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_matrix(path, cm):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true\\pred"] + NAMES)
        for name, row in zip(NAMES, cm):
            w.writerow([name] + [int(x) for x in row])


def ms(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def plot_confusion(cm, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(LABELS, NAMES, rotation=30, ha="right")
    ax.set_yticks(LABELS, NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in LABELS:
        for j in LABELS:
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center",
                    va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────
def load_data(data_dir, features):
    if features == "9d":
        x_path = os.path.join(data_dir, "X_9d.npy")
    else:
        x_path = os.path.join(data_dir, "X_6d.npy")
        if not os.path.exists(x_path):
            x_path = os.path.join(data_dir, "X.npy")
    if not os.path.exists(x_path):
        sys.exit(f"Missing {x_path}. Run trsp_stgcn/src/preprocess.py "
                 f"(6d) or preprocess_9d.py (9d) first.")
    X = np.load(x_path).astype(np.float32)
    y = np.load(os.path.join(data_dir, "y.npy")).astype(np.int64)
    s = np.load(os.path.join(data_dir, "subjects.npy")).astype(str)
    return X, y, s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data", "processed"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--subjects", nargs="*", help="only run these held-out subjects")
    ap.add_argument("--epochs", type=int, help="override epochs (smoke tests)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = {**DEFAULTS, **json.load(fh)}
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.epochs:
        cfg["epochs"] = args.epochs
    assert cfg["model_selection"] in ("val", "last", "test_f1_legacy")
    assert cfg["loss"] in ("focal", "weighted_ce")

    out_dir = os.path.join(args.out, cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(out_dir, "env.json"), "w") as fh:
        json.dump(env_info(), fh, indent=2)

    X, y, s = load_data(args.data_dir, cfg["features"])
    subjects = sorted(set(s.tolist()))
    run_subjects = args.subjects or subjects
    device = torch.device(args.device)
    print(f"[{cfg['name']}] X={X.shape} subjects={len(subjects)} "
          f"seeds={cfg['seeds']} device={device}")

    seed_summaries = []
    total_conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    t0 = time.time()
    for seed in cfg["seeds"]:
        seed_dir = os.path.join(out_dir, f"seed_{seed}")
        fold_dir = os.path.join(seed_dir, "folds")
        os.makedirs(fold_dir, exist_ok=True)

        for fold_idx, subj in enumerate(subjects):
            if subj not in run_subjects:
                continue
            fpath = os.path.join(fold_dir, f"{subj}.npz")
            if os.path.exists(fpath):
                print(f"  seed {seed} | {subj}: done, skipping")
                continue
            te = s == subj
            tr = ~te
            fseed = fold_seed(seed, fold_idx)
            val_subj, Xv, yv = [], None, None
            if cfg["model_selection"] == "val":
                val_subj = pick_val_subjects([x for x in subjects if x != subj],
                                             cfg["val_subjects"], fseed)
                va = np.isin(s, val_subj)
                tr = tr & ~va
                Xv, yv = X[va], y[va]
            ft = time.time()
            probs, a1, a2, best_epoch = train_fold(X[tr], y[tr], X[te], y[te], cfg,
                                                   device, fseed, Xv, yv)
            extra = {} if a1 is None else {"attn_block1": a1, "attn_block2": a2}
            extra["val_subjects"] = np.array(val_subj, dtype=str)
            np.savez_compressed(fpath, subject=subj, index=np.where(te)[0],
                                y_true=y[te], y_pred=probs.argmax(1), probs=probs,
                                selected_epoch=best_epoch, **extra)
            r = fold_row(subj, y[te], probs.argmax(1))
            print(f"  seed {seed} | {subj}: acc={r['acc']:.3f} "
                  f"F1={r['macro_f1']:.3f} epoch={best_epoch} val={val_subj} "
                  f"({time.time() - ft:.0f}s)")

        # Collect this seed's folds (including ones from earlier runs).
        folds = [np.load(os.path.join(fold_dir, f"{subj}.npz"))
                 for subj in subjects
                 if os.path.exists(os.path.join(fold_dir, f"{subj}.npz"))]
        if len(folds) < len(subjects):
            print(f"  seed {seed}: {len(folds)}/{len(subjects)} folds done, "
                  f"summary skipped for this seed")
            continue

        pred_rows, fold_rows = [], []
        for f in folds:
            subj = str(f["subject"])
            fold_rows.append(fold_row(subj, f["y_true"], f["y_pred"]))
            for idx, t, p, pr in zip(f["index"], f["y_true"], f["y_pred"], f["probs"]):
                row = {"subject": subj, "window_index": int(idx),
                       "y_true": int(t), "y_pred": int(p)}
                row.update({f"p_{n}": float(v) for n, v in zip(NAMES, pr)})
                pred_rows.append(row)
        write_csv(os.path.join(seed_dir, "predictions.csv"), pred_rows)
        write_csv(os.path.join(seed_dir, "fold_metrics.csv"), fold_rows)

        yt = np.array([r["y_true"] for r in pred_rows])
        yp = np.array([r["y_pred"] for r in pred_rows])
        pm = pooled_metrics(yt, yp)
        write_csv(os.path.join(seed_dir, "per_class.csv"),
                  [{"class": n, **v} for n, v in pm["per_class"].items()])
        write_matrix(os.path.join(seed_dir, "confusion.csv"), pm["confusion"])
        total_conf += pm["confusion"]
        seed_summaries.append({
            "seed": seed,
            "selected_epochs": {str(f["subject"]): int(f["selected_epoch"]) for f in folds},
            "val_subjects": {str(f["subject"]): f["val_subjects"].tolist()
                             for f in folds if "val_subjects" in f},
            "fold_mean_acc": float(np.mean([r["acc"] for r in fold_rows])),
            "fold_mean_macro_f1": float(np.mean([r["macro_f1"] for r in fold_rows])),
            "fold_std_macro_f1": float(np.std([r["macro_f1"] for r in fold_rows], ddof=1)),
            "pooled_acc": float(pm["acc"]),
            "pooled_macro_f1": float(pm["macro_f1"]),
            "per_class_f1": {n: float(v["f1"]) for n, v in pm["per_class"].items()},
            "per_class_precision": {n: float(v["precision"]) for n, v in pm["per_class"].items()},
            "per_class_recall": {n: float(v["recall"]) for n, v in pm["per_class"].items()},
        })

    if not seed_summaries:
        print("No seed has all folds finished yet; nothing to summarise.")
        return

    keys = ["fold_mean_acc", "fold_mean_macro_f1", "pooled_acc", "pooled_macro_f1"]
    summary = {
        "name": cfg["name"],
        "n_seeds": len(seed_summaries),
        "seeds": [x["seed"] for x in seed_summaries],
        "n_subjects": len(subjects),
        "model_selection": cfg["model_selection"],
        "across_seeds": {k: ms([x[k] for x in seed_summaries]) for k in keys},
        "per_class_across_seeds": {
            metric: {n: ms([x[f"per_class_{metric}"][n] for x in seed_summaries])
                     for n in NAMES}
            for metric in ("precision", "recall", "f1")},
        "per_seed": seed_summaries,
        "runtime_sec_this_call": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    write_matrix(os.path.join(out_dir, "confusion_all_seeds.csv"), total_conf)
    plot_confusion(total_conf, os.path.join(out_dir, "confusion_all_seeds.png"),
                   f"{cfg['name']} (LOSO, {len(seed_summaries)} seeds)")

    a = summary["across_seeds"]
    lines = [f"# {cfg['name']}",
             "",
             f"LOSO over {len(subjects)} subjects, {len(seed_summaries)} seeds "
             f"({summary['seeds']}), model selection: `{cfg['model_selection']}`.",
             "Values are mean ± std across seeds.",
             "",
             "| Metric | Value |", "|---|---|"]
    for k in keys:
        lines.append(f"| {k} | {a[k]['mean']:.4f} ± {a[k]['std']:.4f} |")
    lines += ["", "| Class | Precision | Recall | F1 |", "|---|---|---|---|"]
    pc = summary["per_class_across_seeds"]
    for n in NAMES:
        lines.append("| " + n + " | " + " | ".join(
            f"{pc[m][n]['mean']:.3f} ± {pc[m][n]['std']:.3f}"
            for m in ("precision", "recall", "f1")) + " |")
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
