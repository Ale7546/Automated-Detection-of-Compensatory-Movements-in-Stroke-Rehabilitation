"""
ablation.py  --  Phase 4 Ablation Study (2x2 Factorial)

Runs 4 model variants automatically in sequence:
    V1: 6D features + Weighted CE Loss  (Base -- already done, re-run for fairness)
    V2: 9D features + Weighted CE Loss  (+Velocity)
    V3: 6D features + Focal Loss        (+FocalLoss)
    V4: 9D features + Focal Loss        (Full Model)

Usage:
    python src/ablation.py

Outputs:
    experiments/ablation_results.npy   -- dict of per-variant fold metrics
    experiments/ablation_summary.txt   -- printed table for the paper
    experiments/best_model_V4.pt       -- best checkpoint for the full model
"""

import os
import sys
import time
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.dataset import RehabDataset
from src.stgcn   import STGCN
from src.utils   import CLASS_NAMES, CLASS_WEIGHTS

WORKSPACE = os.environ.get("TRSP_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC_DIR   = os.path.join(WORKSPACE, "data", "processed")
EXP_DIR    = os.path.join(WORKSPACE, "experiments")
os.makedirs(EXP_DIR, exist_ok=True)

# ── Hyperparameters (same as Phase 3 for fair comparison) ─────────────────────
BATCH_SIZE   = 32
EPOCHS       = 60
LR           = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT      = 0.3
LOG_EVERY    = 10
TEMP_THRESH  = 75
COOL_TARGET  = 65
COOL_WAIT    = 15

# ── 4 Ablation Variants ────────────────────────────────────────────────────────
VARIANTS = [
    {"name": "V1_Base",      "feat_dim": 6, "loss": "weighted_ce"},
    {"name": "V2_Velocity",  "feat_dim": 9, "loss": "weighted_ce"},
    {"name": "V3_FocalLoss", "feat_dim": 6, "loss": "focal"},
    {"name": "V4_Full",      "feat_dim": 9, "loss": "focal"},
]


# ── Focal Loss ─────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss (Lin et al. 2017).
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma (float): Focusing parameter. Default: 2.
        weight (Tensor): Per-class weights (same as CrossEntropyLoss weight arg).
    """
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight   # (num_classes,)

    def forward(self, logits, targets):
        # logits: (B, C), targets: (B,)
        ce_loss  = F.cross_entropy(logits, targets,
                                   weight=self.weight, reduction="none")  # (B,)
        pt       = torch.exp(-ce_loss)                                    # (B,)
        focal    = ((1 - pt) ** self.gamma) * ce_loss                     # (B,)
        return focal.mean()


# ── Helpers ────────────────────────────────────────────────────────────────────
def fmt_time(s):
    m, s = divmod(int(s), 60)
    return f"{m}m {s:02d}s"

def bar(cur, total, w=20):
    f = int(w * cur / total)
    return "[" + "#" * f + "-" * (w - f) + "]"

def get_gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            encoding="utf-8", stderr=subprocess.DEVNULL)
        return int(out.strip())
    except Exception:
        return None

def cool_down_gpu():
    temp = get_gpu_temp()
    if temp is None or temp < TEMP_THRESH:
        return temp
    print(f"\n  [THERMAL] GPU at {temp}C >= {TEMP_THRESH}C. Cooling to {COOL_TARGET}C...")
    while temp is not None and temp > COOL_TARGET:
        print(f"  --> {temp}C. Waiting {COOL_WAIT}s...")
        time.sleep(COOL_WAIT)
        temp = get_gpu_temp()
    print(f"  [THERMAL] Cooled to {temp}C. Resuming.\n")
    return temp

def make_weighted_sampler(y):
    class_counts = np.bincount(y)
    weights = 1.0 / class_counts[y]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(y), replacement=True)

def build_criterion(loss_type, device):
    w = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32).to(device)
    if loss_type == "focal":
        return FocalLoss(gamma=2.0, weight=w)
    return nn.CrossEntropyLoss(weight=w)


# ── Single Fold ────────────────────────────────────────────────────────────────
def train_one_fold(X_train, y_train, X_test, y_test,
                   feat_dim, loss_type, device, fold_label):

    train_ds = RehabDataset(X_train, y_train)
    test_ds  = RehabDataset(X_test,  y_test)

    sampler      = make_weighted_sampler(y_train)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    model     = STGCN(in_channels=feat_dim, num_classes=4, dropout=DROPOUT).to(device)
    criterion = build_criterion(loss_type, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_f1, best_state = 0.0, None
    fold_start = time.time()

    print(f"  {'Epoch':>5} | {'Loss':>8} | {'Val Acc':>8} | {'Val F1':>7} | Time")
    print(f"  {'-'*5}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-------")

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        if (epoch + 1) % LOG_EVERY == 0 or epoch == 0:
            model.eval()
            preds, labels = [], []
            with torch.no_grad():
                for X_b, y_b in test_loader:
                    p = model(X_b.to(device)).argmax(dim=1).cpu()
                    preds.extend(p.numpy())
                    labels.extend(y_b.numpy())
            val_f1  = f1_score(labels, preds, average="macro", zero_division=0)
            val_acc = accuracy_score(labels, preds)
            elapsed = time.time() - fold_start
            eta     = (EPOCHS - epoch - 1) * (elapsed / (epoch + 1))
            marker  = " *" if val_f1 > best_f1 else ""
            print(f"  {epoch+1:>5} | {epoch_loss/len(train_loader):>8.4f} | "
                  f"{val_acc:>8.3f} | {val_f1:>7.3f} | "
                  f"{bar(epoch+1, EPOCHS)} ETA {fmt_time(eta)}{marker}")
            if val_f1 > best_f1:
                best_f1    = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            p = model(X_b.to(device)).argmax(dim=1).cpu()
            all_preds.extend(p.numpy())
            all_labels.extend(y_b.numpy())

    acc    = accuracy_score(all_labels, all_preds)
    f1     = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    report = classification_report(all_labels, all_preds,
                                   labels=sorted(CLASS_NAMES.keys()),
                                   target_names=list(CLASS_NAMES.values()),
                                   zero_division=0)
    cm     = confusion_matrix(all_labels, all_preds)
    return acc, f1, report, cm, model


# ── Run One Variant ────────────────────────────────────────────────────────────
def run_variant(variant, X, y, subjects, device):
    name     = variant["name"]
    feat_dim = variant["feat_dim"]
    loss_type= variant["loss"]

    print(f"\n{'#'*60}")
    print(f"  VARIANT: {name}  |  Features: {feat_dim}D  |  Loss: {loss_type}")
    print(f"{'#'*60}")

    unique_subjects = sorted(set(subjects))
    total_folds     = len(unique_subjects)
    fold_accs, fold_f1s = [], []
    best_f1_overall  = 0.0
    best_model       = None
    run_start        = time.time()

    for fold_idx, test_subj in enumerate(unique_subjects):
        elapsed_str = ""
        if fold_idx > 0:
            avg_t   = (time.time() - run_start) / fold_idx
            eta_str = fmt_time(avg_t * (total_folds - fold_idx))
            elapsed_str = f"  Overall ETA: {eta_str}"

        print(f"\n{'='*60}")
        print(f"  FOLD {fold_idx+1:02d}/{total_folds}  |  Test: {test_subj}{elapsed_str}")
        print(f"{'='*60}")

        mask_test  = subjects == test_subj
        mask_train = ~mask_test
        X_train, y_train = X[mask_train], y[mask_train]
        X_test,  y_test  = X[mask_test],  y[mask_test]

        if len(X_test) == 0:
            print("  [SKIP] Empty test set.")
            continue

        print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}")

        acc, f1, report, cm, model = train_one_fold(
            X_train, y_train, X_test, y_test,
            feat_dim, loss_type, device, test_subj)

        fold_accs.append(acc)
        fold_f1s.append(f1)

        print(f"\n  RESULT  Acc={acc:.4f}  F1={f1:.4f}")
        print(report)
        print(f"  CM:\n{cm}")

        if f1 > best_f1_overall:
            best_f1_overall = f1
            best_model = model
            torch.save(model.state_dict(),
                       os.path.join(EXP_DIR, f"best_model_{name}.pt"))
            print(f"  >> New best {name} model saved (F1={f1:.4f})")

        print(f"\n  -- Running mean ({len(fold_accs)} folds) --")
        print(f"     Acc: {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")
        print(f"     F1 : {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")
        temp = get_gpu_temp()
        if temp is not None:
            print(f"     GPU: {temp}C {'[HOT]' if temp >= TEMP_THRESH else '[OK]'}")
        cool_down_gpu()

    total_time = time.time() - run_start
    print(f"\n  {name} DONE in {fmt_time(total_time)}")
    print(f"  Mean Acc = {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")
    print(f"  Mean F1  = {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")

    return {
        "name":      name,
        "feat_dim":  feat_dim,
        "loss":      loss_type,
        "fold_accs": fold_accs,
        "fold_f1s":  fold_f1s,
        "mean_acc":  np.mean(fold_accs),
        "mean_f1":   np.mean(fold_f1s),
        "std_acc":   np.std(fold_accs),
        "std_f1":    np.std(fold_f1s),
    }


# ── Main ───────────────────────────────────────────────────────────────────────
def run_ablation():
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("="*60)
    print("  PHASE 4 ABLATION STUDY -- ST-GCN Stroke Rehabilitation")
    print("="*60)
    print(f"  Device  : {device} ({gpu_name})")
    print(f"  Variants: {len(VARIANTS)}")
    print(f"  Epochs  : {EPOCHS}/fold")
    print("="*60)

    # Load both feature sets -- both derived from same 3909-window pipeline for fair comparison
    X_6d = np.load(os.path.join(PROC_DIR, "X_6d.npy"))   # (3909, 64, 25, 6) pos+bone
    X_9d = np.load(os.path.join(PROC_DIR, "X_9d.npy"))   # (3909, 64, 25, 9) pos+bone+vel
    y    = np.load(os.path.join(PROC_DIR, "y.npy"))
    s    = np.load(os.path.join(PROC_DIR, "subjects.npy"))

    print(f"\n  X_6d: {X_6d.shape}  X_9d: {X_9d.shape}  y: {y.shape}")
    print(f"  NOTE: X_6d sliced from X_9d -- identical windows for fair ablation.")


    all_results = []
    ablation_start = time.time()

    for variant in VARIANTS:
        X = X_9d if variant["feat_dim"] == 9 else X_6d
        result = run_variant(variant, X, y, s, device)
        all_results.append(result)
        # Save intermediate results after each variant
        np.save(os.path.join(EXP_DIR, "ablation_results.npy"),
                {r["name"]: r for r in all_results})

    # ── Final Summary Table ────────────────────────────────────────────────
    total_time = time.time() - ablation_start

    summary_lines = [
        "",
        "="*70,
        "  ABLATION STUDY RESULTS  --  Phase 4 Complete",
        "="*70,
        f"  {'Variant':<20} {'Features':<12} {'Loss':<14} {'Acc':>8} {'F1':>8}",
        f"  {'-'*20}-+-{'-'*12}-+-{'-'*14}-+-{'-'*8}-+-{'-'*8}",
    ]
    for r in all_results:
        summary_lines.append(
            f"  {r['name']:<20} {str(r['feat_dim'])+'D':<12} {r['loss']:<14} "
            f"{r['mean_acc']:>8.4f} {r['mean_f1']:>8.4f}"
        )

    summary_lines += [
        "="*70,
        "",
        "  Baselines for reference:",
        "    SVM    Acc=0.8330  F1=0.5810",
        "    BiLSTM Acc=0.6900  F1=0.4300",
        "",
        f"  Total ablation time: {fmt_time(total_time)}",
        "="*70,
    ]

    summary = "\n".join(summary_lines)
    print(summary)

    with open(os.path.join(EXP_DIR, "ablation_summary.txt"), "w") as f:
        f.write(summary)

    np.save(os.path.join(EXP_DIR, "ablation_results.npy"),
            {r["name"]: r for r in all_results})
    print(f"\n  Results saved -> experiments/ablation_results.npy")
    print(f"  Summary  saved -> experiments/ablation_summary.txt")


if __name__ == "__main__":
    run_ablation()
