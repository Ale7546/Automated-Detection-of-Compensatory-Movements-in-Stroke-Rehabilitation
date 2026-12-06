"""
train_augmented.py  --  Phase 4 V6: ST-GCN + Spatial Attention + Augmentation

V6 = V5 (9D + Focal Loss + Attention) + minority-class data augmentation.

Augmentation strategy (applied per fold, on training split only):
    - Classes 1, 2, 3 (ShoulderElev, TrunkRotation, TrunkLean) each get
      2 extra augmented copies per original sample.
    - Augmentations: Y-rotation (+-10deg), Gaussian jitter (sigma=0.01),
      temporal shift (+-4 frames), applied randomly in combination.
    - Correct class (0) is NOT augmented -- it is already dominant.

Expected class distribution per fold after augmentation:
    Before: Correct=2964, ShoulderElev=271, TrunkRotation=440, TrunkLean=234
    After:  Correct=2964, ShoulderElev=813, TrunkRotation=1320, TrunkLean=702
    Ratio improvement: 12:1 -> ~1.7:1

Usage:
    python src/train_augmented.py

Outputs:
    experiments/best_model_V6.pt
    experiments/augmented_results.npy
    experiments/attention_weights_v6/  (updated attention figures)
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
from sklearn.metrics import (f1_score, accuracy_score,
                             classification_report, confusion_matrix)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.dataset  import RehabDataset
from src.stgcn    import STGCN
from src.utils    import CLASS_NAMES, CLASS_WEIGHTS
from src.augment  import augment_minority_classes

WORKSPACE = os.environ.get("TRSP_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC_DIR   = os.path.join(WORKSPACE, "data", "processed")
EXP_DIR    = os.path.join(WORKSPACE, "experiments")
ATTN_DIR   = os.path.join(EXP_DIR, "attention_weights_v6")
os.makedirs(EXP_DIR,  exist_ok=True)
os.makedirs(ATTN_DIR, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
BATCH_SIZE    = 32
EPOCHS        = 100
LR            = 1e-3
WEIGHT_DECAY  = 1e-4
DROPOUT       = 0.3
LOG_EVERY     = 10
TEMP_THRESH   = 75
COOL_TARGET   = 65
COOL_WAIT     = 15
FEAT_DIM      = 9
AUG_COPIES    = 2       # extra augmented copies per minority sample


# ── Focal Loss ────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce  = F.cross_entropy(logits, targets, weight=self.weight,
                              reduction="none")
        pt  = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


# ── Helpers ───────────────────────────────────────────────────────────────────
def fmt_time(s):
    m, s = divmod(int(s), 60)
    return f"{m}m {s:02d}s"

def bar(cur, total, w=20):
    f = int(w * cur / total)
    return "[" + "#" * f + "-" * (w - f) + "]"

def get_gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"],
            encoding="utf-8", stderr=subprocess.DEVNULL)
        return int(out.strip())
    except Exception:
        return None

def cool_down_gpu():
    temp = get_gpu_temp()
    if temp is None or temp < TEMP_THRESH:
        return temp
    print(f"\n  [THERMAL] GPU at {temp}C. Cooling to {COOL_TARGET}C...")
    while temp is not None and temp > COOL_TARGET:
        print(f"  --> {temp}C. Waiting {COOL_WAIT}s...")
        time.sleep(COOL_WAIT)
        temp = get_gpu_temp()
    print(f"  [THERMAL] Cooled to {temp}C. Resuming.\n")
    return temp

def make_sampler(y):
    counts  = np.bincount(y)
    weights = 1.0 / counts[y]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(y), replacement=True)


# ── Single Fold ───────────────────────────────────────────────────────────────
def train_one_fold(X_train, y_train, X_test, y_test, device):
    # ── Apply augmentation to training split only ─────────────────────────
    print(f"  Augmenting minority classes (x{AUG_COPIES} copies each)...")
    X_train_aug, y_train_aug = augment_minority_classes(
        X_train, y_train, minority_classes=(1, 2, 3), copies=AUG_COPIES)

    dist_before = dict(zip(*np.unique(y_train,     return_counts=True)))
    dist_after  = dict(zip(*np.unique(y_train_aug, return_counts=True)))
    print(f"  Train before aug: { {CLASS_NAMES[k]:v for k,v in dist_before.items()} }")
    print(f"  Train after  aug: { {CLASS_NAMES[k]:v for k,v in dist_after.items()} }")
    print(f"  Total training samples: {len(X_train)} -> {len(X_train_aug)}")

    train_ds = RehabDataset(X_train_aug, y_train_aug)
    test_ds  = RehabDataset(X_test,      y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=make_sampler(y_train_aug))
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    model     = STGCN(in_channels=FEAT_DIM, num_classes=4,
                      dropout=DROPOUT, use_attention=True).to(device)
    w         = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32).to(device)
    criterion = FocalLoss(gamma=2.0, weight=w)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR,
                                 weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_f1, best_state = 0.0, None
    fold_start = time.time()

    print(f"\n  {'Epoch':>5} | {'Loss':>8} | {'Val Acc':>8} | {'Val F1':>7} | Progress")
    print(f"  {'-'*5}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+---------")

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
            preds, labs = [], []
            with torch.no_grad():
                for X_b, y_b in test_loader:
                    p = model(X_b.to(device)).argmax(dim=1).cpu()
                    preds.extend(p.numpy())
                    labs.extend(y_b.numpy())
            val_f1  = f1_score(labs, preds, average="macro", zero_division=0)
            val_acc = accuracy_score(labs, preds)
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

    # ── Final eval + attention extraction ─────────────────────────────────
    model.eval()
    all_preds, all_labels = [], []
    attn1_by_class = {c: [] for c in range(4)}
    attn2_by_class = {c: [] for c in range(4)}

    with torch.no_grad():
        for X_b, y_b in test_loader:
            logits, a1, a2 = model.forward_with_attention(X_b.to(device))
            p = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(p)
            all_labels.extend(y_b.numpy())
            for i, cls in enumerate(p):
                attn1_by_class[cls].append(a1[i].cpu().numpy())
                attn2_by_class[cls].append(a2[i].cpu().numpy())

    acc    = accuracy_score(all_labels, all_preds)
    f1     = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    report = classification_report(
        all_labels, all_preds,
        labels=sorted(CLASS_NAMES.keys()),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    mean_attn1 = {c: np.mean(v, axis=0) if v else np.zeros(25)
                  for c, v in attn1_by_class.items()}
    mean_attn2 = {c: np.mean(v, axis=0) if v else np.zeros(25)
                  for c, v in attn2_by_class.items()}

    return acc, f1, report, cm, model, mean_attn1, mean_attn2


# ── LOSO Loop ─────────────────────────────────────────────────────────────────
def run():
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("="*62)
    print("  ST-GCN V6: Attention + Augmentation  --  Phase 4")
    print("="*62)
    print(f"  Device     : {device} ({gpu_name})")
    print(f"  Features   : {FEAT_DIM}D (pos + bone + velocity)")
    print(f"  Loss       : Focal Loss (gamma=2)")
    print(f"  Attention  : SpatialAttention after blocks 1 & 2")
    print(f"  Augment    : x{AUG_COPIES} copies of minority classes per fold")
    print(f"  Epochs     : {EPOCHS} per fold")
    print(f"\n  Rollback:  experiments/checkpoint_v5_backup/ (V5 safe)")
    print("="*62)

    X = np.load(os.path.join(PROC_DIR, "X_9d.npy"))
    y = np.load(os.path.join(PROC_DIR, "y.npy"))
    s = np.load(os.path.join(PROC_DIR, "subjects.npy"))
    print(f"\n  X: {X.shape}  y: {y.shape}")
    dist = dict(zip(*np.unique(y, return_counts=True)))
    print(f"  Class dist: { {CLASS_NAMES[k]:int(v) for k,v in dist.items()} }")

    unique_subjects = sorted(set(s))
    total_folds     = len(unique_subjects)
    fold_accs, fold_f1s = [], []
    best_f1_overall  = 0.0
    run_start        = time.time()
    global_attn1     = {c: [] for c in range(4)}
    global_attn2     = {c: [] for c in range(4)}

    for fold_idx, test_subj in enumerate(unique_subjects):
        eta_str = ""
        if fold_idx > 0:
            avg_t   = (time.time() - run_start) / fold_idx
            eta_str = f"  ETA: {fmt_time(avg_t * (total_folds - fold_idx))}"

        print(f"\n{'='*62}")
        print(f"  FOLD {fold_idx+1:02d}/{total_folds}  |  Test: {test_subj}{eta_str}")
        print(f"{'='*62}")

        mask_test  = s == test_subj
        mask_train = ~mask_test
        X_train, y_train = X[mask_train], y[mask_train]
        X_test,  y_test  = X[mask_test],  y[mask_test]

        if len(X_test) == 0:
            print("  [SKIP] Empty test set.")
            continue

        dist_test = dict(zip(*np.unique(y_test, return_counts=True)))
        print(f"  Test: {len(X_test)} | "
              f"{ {CLASS_NAMES[k]:int(v) for k,v in dist_test.items()} }\n")

        acc, f1, report, cm, model, attn1, attn2 = train_one_fold(
            X_train, y_train, X_test, y_test, device)

        fold_accs.append(acc)
        fold_f1s.append(f1)

        for c in range(4):
            if attn1[c].any(): global_attn1[c].append(attn1[c])
            if attn2[c].any(): global_attn2[c].append(attn2[c])

        print(f"\n  RESULT  Acc={acc:.4f}  F1={f1:.4f}")
        print(report)
        print(f"  CM:\n{cm}")

        if f1 > best_f1_overall:
            best_f1_overall = f1
            torch.save(model.state_dict(),
                       os.path.join(EXP_DIR, "best_model_V6.pt"))
            print(f"  >> New best V6 model saved (F1={f1:.4f})")

        print(f"\n  -- Running mean ({len(fold_accs)} folds) --")
        print(f"     Acc: {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")
        print(f"     F1 : {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")
        temp = get_gpu_temp()
        if temp: print(f"     GPU: {temp}C {'[HOT]' if temp >= TEMP_THRESH else '[OK]'}")
        cool_down_gpu()

    # Save attention weights
    mean_a1 = {c: np.mean(v, axis=0) if v else np.zeros(25)
                for c, v in global_attn1.items()}
    mean_a2 = {c: np.mean(v, axis=0) if v else np.zeros(25)
                for c, v in global_attn2.items()}
    np.save(os.path.join(ATTN_DIR, "mean_attn_block1.npy"), mean_a1)
    np.save(os.path.join(ATTN_DIR, "mean_attn_block2.npy"), mean_a2)

    total_time = time.time() - run_start
    print(f"\n{'='*62}")
    print(f"  V6 COMPLETE  |  {fmt_time(total_time)}")
    print(f"{'='*62}")
    print(f"  V6 Acc : {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")
    print(f"  V6 F1  : {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")
    print(f"\n  Model Progression:")
    print(f"    V1 (Base ST-GCN)         : F1=0.4069")
    print(f"    V4 (9D + Focal)          : F1=0.4173")
    print(f"    V5 (9D + Focal + Attn)   : F1=0.4837")
    print(f"    V6 (V5 + Augmentation)   : F1={np.mean(fold_f1s):.4f}")
    delta = np.mean(fold_f1s) - 0.4837
    print(f"    Delta vs V5              : {delta:+.4f}")
    print(f"    SVM Baseline             : F1=0.5810")
    print(f"{'='*62}")

    results = {
        "name":      "V6_Augmented",
        "fold_accs": fold_accs,
        "fold_f1s":  fold_f1s,
        "mean_acc":  np.mean(fold_accs),
        "mean_f1":   np.mean(fold_f1s),
        "std_acc":   np.std(fold_accs),
        "std_f1":    np.std(fold_f1s),
    }
    np.save(os.path.join(EXP_DIR, "augmented_results.npy"), results)
    print(f"\n  Saved -> experiments/augmented_results.npy")
    print(f"  Rollback available at: experiments/checkpoint_v5_backup/")
    return results


if __name__ == "__main__":
    run()
