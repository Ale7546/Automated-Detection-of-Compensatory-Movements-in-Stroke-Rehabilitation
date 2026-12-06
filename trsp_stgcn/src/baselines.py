"""
baselines.py  —  Baseline models for Phase 3 comparison
Implements SVM and Bi-LSTM baselines to compare against ST-GCN.

Run:
    python src/baselines.py
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, f1_score,
                             accuracy_score, confusion_matrix)

# Add src to path
sys.path.append(os.path.dirname(__file__))
from dataset import RehabDataset, get_loso_splits
from utils import CLASS_NAMES

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR  = os.path.join(WORKSPACE, "data", "processed")

# ── SVM Baseline ─────────────────────────────────────────────────────────────

class SVMBaseline:
    """
    Flatten each window to a 1-D feature vector and classify with SVM.
    Features: mean + std of each joint's XYZ over the window = 25*3*2 = 150 dims
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = SVC(kernel="rbf", C=10, gamma="scale",
                          class_weight="balanced", random_state=42)

    def _extract_features(self, X):
        """
        X: np.array (N, T, V, C)
        returns: np.array (N, V*C*2)  — mean + std per joint per feature
        """
        mean = X.mean(axis=1).reshape(len(X), -1)   # (N, V*C)
        std  = X.std(axis=1).reshape(len(X), -1)    # (N, V*C)
        return np.concatenate([mean, std], axis=1)   # (N, V*C*2)

    def fit(self, X_train, y_train):
        feats = self._extract_features(X_train)
        feats = self.scaler.fit_transform(feats)
        self.model.fit(feats, y_train)

    def predict(self, X_test):
        feats = self._extract_features(X_test)
        feats = self.scaler.transform(feats)
        return self.model.predict(feats)


# ── Bi-LSTM Baseline ─────────────────────────────────────────────────────────

class BiLSTMBaseline(nn.Module):
    """
    Bi-directional LSTM on flattened skeleton sequences.
    Input:  (batch, T, V*C)  — T frames, V joints × C features flattened
    Output: (batch, num_classes)
    """
    def __init__(self, input_size=25*6, hidden_size=128,
                 num_layers=2, num_classes=4, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size * 2, num_classes)  # ×2 for bidirectional

    def forward(self, x):
        # x: (B, C, T, V) from DataLoader — rearrange to (B, T, V*C)
        if x.dim() == 4:                          # (B, C, T, V)
            B, C, T, V = x.shape
            x = x.permute(0, 2, 3, 1)            # (B, T, V, C)
            x = x.reshape(B, T, V * C)           # (B, T, V*C)
        out, _ = self.lstm(x)                     # (B, T, H*2)
        out = self.dropout(out[:, -1, :])         # last timestep
        return self.fc(out)                       # (B, num_classes)


# ── Training & Evaluation Helpers ────────────────────────────────────────────

def train_bilstm_fold(train_loader, test_loader, device,
                      epochs=30, lr=1e-3, class_weights=None):
    model = BiLSTMBaseline().to(device)
    weight = torch.tensor(class_weights, dtype=torch.float32).to(device) \
             if class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()

    # Evaluate
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = model(X_batch.to(device)).argmax(dim=1).cpu()
            all_preds.extend(preds.numpy())
            all_labels.extend(y_batch.numpy())

    return np.array(all_preds), np.array(all_labels)


def evaluate(preds, labels, class_names):
    acc  = accuracy_score(labels, preds)
    f1   = f1_score(labels, preds, average="macro", zero_division=0)
    all_labels = sorted(class_names.keys())
    report = classification_report(labels, preds,
                                   labels=all_labels,
                                   target_names=list(class_names.values()),
                                   zero_division=0)
    return acc, f1, report


# ── LOSO Evaluation Loop ──────────────────────────────────────────────────────

def run_baselines():
    print("Loading data...")
    X = np.load(os.path.join(PROC_DIR, "X.npy"))
    y = np.load(os.path.join(PROC_DIR, "y.npy"))
    s = np.load(os.path.join(PROC_DIR, "subjects.npy"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    class_weights = [1.0, 11.0, 6.8, 12.7]

    svm_accs, svm_f1s   = [], []
    lstm_accs, lstm_f1s = [], []

    unique_subjects = sorted(set(s))

    for fold, test_subj in enumerate(unique_subjects):
        print(f"\n-- Fold {fold+1:02d}/{len(unique_subjects)} | Test: {test_subj} --")

        test_mask  = s == test_subj
        train_mask = ~test_mask

        X_train, y_train = X[train_mask], y[train_mask]
        X_test,  y_test  = X[test_mask],  y[test_mask]

        if len(X_test) == 0:
            print("  [SKIP] Empty test set.")
            continue

        # ── SVM ──────────────────────────────────────────────────────────────
        svm = SVMBaseline()
        svm.fit(X_train, y_train)
        svm_preds = svm.predict(X_test)
        svm_acc, svm_f1, _ = evaluate(svm_preds, y_test, CLASS_NAMES)
        svm_accs.append(svm_acc); svm_f1s.append(svm_f1)
        print(f"  SVM:    Acc={svm_acc:.3f}  F1(macro)={svm_f1:.3f}")

        # ── Bi-LSTM ───────────────────────────────────────────────────────────
        train_ds = RehabDataset(X_train, y_train)
        test_ds  = RehabDataset(X_test,  y_test)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False)

        lstm_preds, lstm_labels = train_bilstm_fold(
            train_loader, test_loader, device,
            epochs=30, class_weights=class_weights)
        lstm_acc, lstm_f1, _ = evaluate(lstm_preds, lstm_labels, CLASS_NAMES)
        lstm_accs.append(lstm_acc); lstm_f1s.append(lstm_f1)
        print(f"  BiLSTM: Acc={lstm_acc:.3f}  F1(macro)={lstm_f1:.3f}")

    print("\n" + "="*50)
    print("LOSO SUMMARY")
    print("="*50)
    print(f"SVM    — Mean Acc: {np.mean(svm_accs):.3f}  Mean F1: {np.mean(svm_f1s):.3f}")
    print(f"BiLSTM — Mean Acc: {np.mean(lstm_accs):.3f}  Mean F1: {np.mean(lstm_f1s):.3f}")

    # Save results
    results = {
        "svm_acc":   np.mean(svm_accs),
        "svm_f1":    np.mean(svm_f1s),
        "lstm_acc":  np.mean(lstm_accs),
        "lstm_f1":   np.mean(lstm_f1s),
        "svm_fold_accs":  svm_accs,
        "lstm_fold_accs": lstm_accs,
    }
    os.makedirs(os.path.join(WORKSPACE, "experiments"), exist_ok=True)
    np.save(os.path.join(WORKSPACE, "experiments", "baseline_results.npy"), results)
    print(f"\nSaved to experiments/baseline_results.npy")
    return results


if __name__ == "__main__":
    run_baselines()
