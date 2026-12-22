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
from src.msgcn import (MSGCN, BatchAugment, load_pretrained,  # noqa: E402
                       prepare_positions)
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
    # ── Step-2 model options (only used when "model" is "msgcn") ──────────
    # "stgcn" = original single-stream ST-GCN on the 6d/9d feature files (V1-V6).
    # "msgcn" = multi-stream ST-GCN (src/msgcn.py) built from joint positions.
    "model": "stgcn",
    "streams": ["joint", "bone", "joint_motion", "bone_motion"],
    "fusion": "mib",             # "early" | "mib" | "late"
    "graph": "spatial",          # "uniform" | "spatial"
    "adaptive_graph": True,
    "head": "gap",               # "gap" | "class_attn"
    "scale_norm": True,
    "view_align": "none",        # "none" | "hips"
    # on-the-fly GPU augmentation, e.g. {"p_correct": 0.5, "p_minority": 1.0}
    # (other keys: rot_deg, scale, jitter, time_crop); null/false = off
    "online_augment": None,
    "label_smoothing": 0.0,      # weighted_ce only
    # tune one additive logit bias per class on the validation subjects
    # (maximise val macro-F1), then apply it to the test subject
    "val_bias_tuning": False,
    "pretrained": None,          # path to NTU-pretrained weights (pretrain_ntu.py)
    "backbone_lr_mult": 1.0,     # lr multiplier for pretrained layers
    "amp": False,                # mixed precision on CUDA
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
def predict(model, loader, device, with_maps):
    """Returns class probabilities and a dict of attention maps (may be empty)."""
    model.eval()
    probs, maps = [], {}
    for X_b, _ in loader:
        X_b = X_b.to(device)
        if with_maps and hasattr(model, "forward_with_maps"):
            logits, ca = model.forward_with_maps(X_b)
            if ca is not None:
                maps.setdefault("class_attn", []).append(ca.float().cpu().numpy())
        elif with_maps:
            logits, a1, a2 = model.forward_with_attention(X_b)
            maps.setdefault("attn_block1", []).append(a1.cpu().numpy())
            maps.setdefault("attn_block2", []).append(a2.cpu().numpy())
        else:
            logits = model(X_b)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs), {k: np.concatenate(v) for k, v in maps.items()}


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


def build_model(cfg, in_channels):
    if cfg["model"] == "msgcn":
        return MSGCN(num_classes=NUM_CLASSES, streams=cfg["streams"], fusion=cfg["fusion"],
                     partition=cfg["graph"], adaptive=cfg["adaptive_graph"],
                     head=cfg["head"], dropout=cfg["dropout"])
    return STGCN(in_channels=in_channels, num_classes=NUM_CLASSES,
                 dropout=cfg["dropout"], use_attention=cfg["use_attention"])


def tune_bias(probs, y, grid=np.arange(-3.0, 3.01, 0.1), passes=3):
    """Per-class additive log-prob bias maximising macro-F1 on (probs, y).
    Classes absent from y keep bias 0. Coordinate ascent, ties keep 0."""
    lp = np.log(np.clip(probs, 1e-8, 1.0))
    b = np.zeros(probs.shape[1])
    present = set(np.unique(y).tolist())

    def score(bb):
        return f1_score(y, (lp + bb).argmax(1), labels=LABELS, average="macro",
                        zero_division=0)
    best = score(b)
    for _ in range(passes):
        for k in range(1, probs.shape[1]):        # class 0 is the reference
            if k not in present:
                continue
            for v in grid:
                bb = b.copy()
                bb[k] = v
                sc = score(bb)
                if sc > best + 1e-9 or (abs(sc - best) <= 1e-9 and abs(v) < abs(b[k])):
                    best, b = sc, bb
    return b, best


def train_fold(X_tr, y_tr, X_te, y_te, cfg, device, seed, X_val=None, y_val=None,
               stop_epoch=None, on_trained=None):
    """
    stop_epoch: end training after this many epochs while keeping the learning-rate
        schedule of cfg["epochs"], as a LOSO fold that selected that epoch had.
        Only valid with model_selection="last" (train_final.py uses it).
    on_trained: called with the final model before the test prediction (to save it).
    """
    if stop_epoch is not None and cfg["model_selection"] != "last":
        raise ValueError('stop_epoch needs model_selection="last"')
    n_epochs = stop_epoch or cfg["epochs"]
    set_seed(seed)
    if cfg["augment"]:
        X_tr, y_tr = augment_minority_classes(X_tr, y_tr, minority_classes=(1, 2, 3),
                                              copies=cfg["augment_copies"])
    g = torch.Generator().manual_seed(seed)
    train_loader = make_loader(X_tr, y_tr, cfg, g)
    test_loader = DataLoader(RehabDataset(X_te, y_te), batch_size=cfg["batch_size"],
                             shuffle=False)

    model = build_model(cfg, X_tr.shape[-1]).to(device)
    params = [{"params": model.parameters()}]
    if cfg["pretrained"]:
        n, tot = load_pretrained(model, cfg["pretrained"])
        print(f"    loaded {n}/{tot} pretrained backbone tensors")
        head = [p for k, p in model.named_parameters() if k.startswith("heads.")]
        body = [p for k, p in model.named_parameters() if not k.startswith("heads.")]
        params = [{"params": body, "lr": cfg["lr"] * cfg["backbone_lr_mult"]},
                  {"params": head}]
    w = (torch.tensor(cfg["class_weights"], dtype=torch.float32, device=device)
         if cfg["class_weights"] else None)
    criterion = (FocalLoss(cfg["focal_gamma"], w, cfg["focal_legacy"]) if cfg["loss"] == "focal"
                 else nn.CrossEntropyLoss(weight=w, label_smoothing=cfg["label_smoothing"]))
    opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"],
                                                       eta_min=cfg["eta_min"])
    aug = BatchAugment(**cfg["online_augment"]) if cfg["online_augment"] else None
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    multi = cfg["model"] == "msgcn"
    with_maps = multi or cfg["use_attention"]

    sel = cfg["model_selection"]
    val_loader = None
    if X_val is not None:
        val_loader = DataLoader(RehabDataset(X_val, y_val), batch_size=cfg["batch_size"],
                                shuffle=False)
    if sel == "val":
        sel_loader, sel_y = val_loader, y_val
    elif sel == "test_f1_legacy":
        sel_loader, sel_y = test_loader, y_te
    best_f1, best_state, best_epoch = -1.0, None, n_epochs
    for epoch in range(n_epochs):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            if aug is not None:
                X_b = aug(X_b, y_b)
            opt.zero_grad()
            with torch.autocast("cuda", enabled=use_amp):
                outs = model.stream_logits(X_b) if multi else [model(X_b)]
                loss = sum(criterion(o.float(), y_b) for o in outs)
            scaler.scale(loss).backward()
            if cfg["grad_clip"]:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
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
    if on_trained is not None:
        on_trained(model)

    probs, maps = predict(model, test_loader, device, with_maps)
    extra = dict(maps)
    bias = np.zeros(NUM_CLASSES)
    if val_loader is not None:
        vp, _ = predict(model, val_loader, device, False)
        extra["val_probs"], extra["val_y"] = vp, y_val
        if cfg["val_bias_tuning"]:
            bias, _ = tune_bias(vp, y_val)
    extra["bias"] = bias
    y_pred = (np.log(np.clip(probs, 1e-8, 1.0)) + bias).argmax(1)
    return probs, y_pred, extra, best_epoch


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
def load_data(data_dir, features, cfg=None):
    if cfg is not None and cfg["model"] == "msgcn":
        # positions only; every stream is rebuilt from them inside the model
        X, y, s = load_data(data_dir, "9d" if os.path.exists(
            os.path.join(data_dir, "X_9d.npy")) else "6d")
        X = prepare_positions(X[..., :3], cfg["scale_norm"], cfg["view_align"])
        return X, y, s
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
    ap.add_argument("--pretrained", help="override the config's pretrained weights path")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = {**DEFAULTS, **json.load(fh)}
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.pretrained:
        cfg["pretrained"] = args.pretrained
    if cfg["pretrained"] and not os.path.exists(cfg["pretrained"]):
        sys.exit(f"Pretrained weights not found: {cfg['pretrained']} (run pretrain_ntu.py)")
    assert cfg["model_selection"] in ("val", "last", "test_f1_legacy")
    if cfg["loss"] == "ce":
        cfg["loss"] = "weighted_ce"   # weights come from class_weights (null = none)
    assert cfg["loss"] in ("focal", "weighted_ce")
    assert cfg["model"] in ("stgcn", "msgcn")

    out_dir = os.path.join(args.out, cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(out_dir, "env.json"), "w") as fh:
        json.dump(env_info(), fh, indent=2)

    X, y, s = load_data(args.data_dir, cfg["features"], cfg)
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
            probs, y_pred, extra, best_epoch = train_fold(X[tr], y[tr], X[te], y[te],
                                                          cfg, device, fseed, Xv, yv)
            extra["val_subjects"] = np.array(val_subj, dtype=str)
            np.savez_compressed(fpath, subject=subj, index=np.where(te)[0],
                                y_true=y[te], y_pred=y_pred, probs=probs,
                                selected_epoch=best_epoch, **extra)
            r = fold_row(subj, y[te], y_pred)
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
        # plain argmax of the probabilities (differs from y_pred only when
        # val_bias_tuning is on), so both can be reported from one run
        yp_raw = np.concatenate([f["probs"].argmax(1) for f in folds])
        yt_raw = np.concatenate([f["y_true"] for f in folds])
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
            "pooled_macro_f1_argmax": float(f1_score(yt_raw, yp_raw, labels=LABELS,
                                                     average="macro", zero_division=0)),
            "per_class_f1": {n: float(v["f1"]) for n, v in pm["per_class"].items()},
            "per_class_precision": {n: float(v["precision"]) for n, v in pm["per_class"].items()},
            "per_class_recall": {n: float(v["recall"]) for n, v in pm["per_class"].items()},
        })

    if not seed_summaries:
        print("No seed has all folds finished yet; nothing to summarise.")
        return

    keys = ["fold_mean_acc", "fold_mean_macro_f1", "pooled_acc", "pooled_macro_f1",
            "pooled_macro_f1_argmax"]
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
