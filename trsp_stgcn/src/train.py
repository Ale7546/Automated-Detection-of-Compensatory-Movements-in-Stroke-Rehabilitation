"""
train.py  --  ST-GCN Training Loop (LOSO Cross-Validation)

Usage:
    python src/train.py

Outputs:
    experiments/stgcn_results.npy   -- per-fold and mean accuracy/F1
    experiments/best_model.pt       -- best checkpoint (highest val F1)
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (f1_score, accuracy_score,
                             classification_report, confusion_matrix)

sys.path.append(os.path.dirname(__file__))
from dataset import RehabDataset, get_loso_splits
from stgcn   import STGCN
from utils   import CLASS_NAMES, CLASS_WEIGHTS

# ── CONFIG ────────────────────────────────────────────────────────────────────
WORKSPACE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR    = os.path.join(WORKSPACE, "data", "processed")
EXP_DIR     = os.path.join(WORKSPACE, "experiments")
os.makedirs(EXP_DIR, exist_ok=True)

BATCH_SIZE   = 32
EPOCHS       = 60
LR           = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT      = 0.3
USE_SAMPLER  = True
LOG_EVERY    = 5     # print progress every N epochs


# ── Helpers ───────────────────────────────────────────────────────────────────
def fmt_time(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s"

def bar(current, total, width=20):
    filled = int(width * current / total)
    return "[" + "#" * filled + "-" * (width - filled) + "]"

def make_weighted_sampler(y):
    class_counts = np.bincount(y)
    weights = 1.0 / class_counts[y]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(y),
        replacement=True,
    )

def get_gpu_temp():
    """Returns GPU temperature in Celsius via nvidia-smi or None if unavailable."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            stderr=subprocess.DEVNULL
        )
        return int(out.strip())
    except Exception:
        return None

def cool_down_gpu(temp_threshold=75, cool_target=65, check_interval=15):
    """
    Checks GPU temperature and pauses execution if temp >= temp_threshold
    until GPU cools down below cool_target.
    """
    temp = get_gpu_temp()
    if temp is None or temp < temp_threshold:
        return temp

    print(f"\n  [THERMAL REGULATION] GPU Temp is high ({temp}°C >= {temp_threshold}°C)!")
    print(f"  Pausing execution to let GPU cool down to <= {cool_target}°C...")

    while temp is not None and temp > cool_target:
        print(f"  --> Current GPU Temp: {temp}°C. Waiting {check_interval}s...")
        time.sleep(check_interval)
        temp = get_gpu_temp()

    print(f"  [THERMAL REGULATION] GPU cooled down to {temp}°C! Resuming next fold...\n")
    return temp




# ── Single Fold Training ──────────────────────────────────────────────────────
def train_one_fold(X_train, y_train, X_test, y_test,
                   device, fold_idx, fold_label, total_folds):

    train_ds = RehabDataset(X_train, y_train)
    test_ds  = RehabDataset(X_test,  y_test)

    if USE_SAMPLER:
        sampler      = make_weighted_sampler(y_train)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model     = STGCN(in_channels=6, num_classes=4, dropout=DROPOUT).to(device)
    weights   = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR,
                                 weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_f1    = 0.0
    best_state = None
    fold_start = time.time()

    print(f"  {'Epoch':>5} | {'Loss':>8} | {'Val Acc':>8} | {'Val F1':>7} | {'LR':>8} | Time")
    print(f"  {'-'*5}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*8}-+-------")

    for epoch in range(EPOCHS):
        epoch_start = time.time()

        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        avg_loss = epoch_loss / len(train_loader)
        current_lr = scheduler.get_last_lr()[0]

        # ── Validate every LOG_EVERY epochs ───────────────────────────────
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
            elapsed = time.time() - epoch_start

            # Progress bar within fold
            progress = bar(epoch + 1, EPOCHS)
            epoch_eta = (EPOCHS - epoch - 1) * elapsed
            marker = " <-- best" if val_f1 > best_f1 and epoch > 0 else ""

            print(f"  {epoch+1:>5} | {avg_loss:>8.4f} | {val_acc:>8.3f} | "
                  f"{val_f1:>7.3f} | {current_lr:>8.2e} | "
                  f"{progress} ETA {fmt_time(epoch_eta)}{marker}")

            if val_f1 > best_f1:
                best_f1    = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    fold_elapsed = time.time() - fold_start
    print(f"\n  Fold {fold_label} training done in {fmt_time(fold_elapsed)} "
          f"| Best val F1: {best_f1:.3f}")

    # ── Final eval with best checkpoint ──────────────────────────────────
    if best_state is not None:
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
    cm = confusion_matrix(all_labels, all_preds)
    return acc, f1, report, cm, model


# ── LOSO Loop ─────────────────────────────────────────────────────────────────
def run_loso():
    print("=" * 60)
    print("  ST-GCN LOSO Training — Stroke Rehabilitation")
    print("=" * 60)

    X = np.load(os.path.join(PROC_DIR, "X.npy"))
    y = np.load(os.path.join(PROC_DIR, "y.npy"))
    s = np.load(os.path.join(PROC_DIR, "subjects.npy"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  Device  : {device} ({gpu_name})")
    print(f"  Samples : {len(X)}  |  Epochs/fold: {EPOCHS}  |  Batch: {BATCH_SIZE}")
    cls_dist = dict(zip(*np.unique(y, return_counts=True)))
    print(f"  Classes : { {CLASS_NAMES[k]:v for k,v in cls_dist.items()} }")
    print("=" * 60 + "\n")

    unique_subjects = sorted(set(s))
    total_folds     = len(unique_subjects)
    fold_accs, fold_f1s = [], []
    best_overall_f1 = 0.0
    run_start       = time.time()

    for fold_idx, test_subj in enumerate(unique_subjects):
        folds_done = fold_idx
        if folds_done > 0:
            elapsed_so_far = time.time() - run_start
            avg_per_fold   = elapsed_so_far / folds_done
            eta_total      = avg_per_fold * (total_folds - folds_done)
            eta_str        = f"  Overall ETA: {fmt_time(eta_total)}"
        else:
            eta_str = ""

        print(f"\n{'='*60}")
        print(f"  FOLD {fold_idx+1:02d}/{total_folds}  |  Test subject: {test_subj}{eta_str}")
        print(f"{'='*60}")

        test_mask  = s == test_subj
        train_mask = ~test_mask
        X_train, y_train = X[train_mask], y[train_mask]
        X_test,  y_test  = X[test_mask],  y[test_mask]

        if len(X_test) == 0:
            print("  [SKIP] Empty test set.")
            continue

        print(f"  Train: {len(X_train)} samples  |  Test: {len(X_test)} samples")
        dist_train = dict(zip(*np.unique(y_train, return_counts=True)))
        dist_test  = dict(zip(*np.unique(y_test,  return_counts=True)))
        print(f"  Train dist: { {CLASS_NAMES[k]:v for k,v in dist_train.items()} }")
        print(f"  Test  dist: { {CLASS_NAMES[k]:v for k,v in dist_test.items()} }\n")

        acc, f1, report, cm, model = train_one_fold(
            X_train, y_train, X_test, y_test,
            device, fold_idx, test_subj, total_folds)

        fold_accs.append(acc)
        fold_f1s.append(f1)

        print(f"\n  RESULT  Acc: {acc:.4f}  |  F1(macro): {f1:.4f}")
        print(f"\n{report}")
        print(f"  Confusion matrix:\n{cm}")

        if f1 > best_overall_f1:
            best_overall_f1 = f1
            torch.save(model.state_dict(),
                       os.path.join(EXP_DIR, "best_model.pt"))
            print(f"\n  >> New best model saved  (F1={f1:.4f})")

        # Rolling summary after each fold
        print(f"\n  -- Running mean after {len(fold_accs)} folds --")
        print(f"     Acc : {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")
        print(f"     F1  : {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")
        
        gpu_temp = get_gpu_temp()
        if gpu_temp is not None:
            temp_status = " [WARNING: HIGH TEMP]" if gpu_temp >= 75 else " [OK]"
            print(f"     GPU Temp : {gpu_temp}°C{temp_status}")

        # Thermal regulation: pause if temp >= 75°C until cooled to <= 65°C
        cool_down_gpu(temp_threshold=75, cool_target=65, check_interval=15)


    # ── Final Summary ─────────────────────────────────────────────────────
    total_time = time.time() - run_start
    print(f"\n{'='*60}")
    print(f"  LOSO COMPLETE  |  Total time: {fmt_time(total_time)}")
    print(f"{'='*60}")
    print(f"  ST-GCN  Mean Acc : {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")
    print(f"  ST-GCN  Mean F1  : {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")
    print(f"  Best fold F1     : {max(fold_f1s):.4f}")
    print(f"\n  Baselines for reference:")
    print(f"    SVM    Acc=0.833  F1=0.581")
    print(f"    BiLSTM Acc=0.690  F1=0.430")
    delta_f1 = np.mean(fold_f1s) - 0.581
    print(f"\n  ST-GCN vs SVM  F1 delta: {delta_f1:+.4f}")
    print(f"{'='*60}\n")

    results = {
        "fold_accs": fold_accs,
        "fold_f1s":  fold_f1s,
        "mean_acc":  np.mean(fold_accs),
        "mean_f1":   np.mean(fold_f1s),
        "std_acc":   np.std(fold_accs),
        "std_f1":    np.std(fold_f1s),
    }
    np.save(os.path.join(EXP_DIR, "stgcn_results.npy"), results)
    print(f"  Results saved -> experiments/stgcn_results.npy")
    print(f"  Best model   -> experiments/best_model.pt")
    return results


if __name__ == "__main__":
    run_loso()
