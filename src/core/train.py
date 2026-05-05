"""
train.py  —  Training pipeline with accuracy improvements
==========================================================
New flags:
  --augment_factor N   augmented copies per sample (default 3)
  --per_exercise       train one model per exercise instead of global
  --epochs 150         more epochs with better early stopping

Usage
-----
# Global model (all exercises):
python train.py --data_dir "path/to/data"

# Per-exercise models (best accuracy for single-exercise webcam use):
python train.py --data_dir "path/to/data" --per_exercise
"""

import os, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import keras
    from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from keras.utils import to_categorical
    from keras.models import load_model as keras_load_model
    import tensorflow as tf
except ImportError:
    import tensorflow as tf
    keras = None
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.utils import to_categorical
    keras_load_model = tf.keras.models.load_model

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from preprocess import build_dataset, split_and_scale, save_scaler
from model import build_bilstm_model, compile_model

SEED = 42
np.random.seed(SEED)
try: tf.random.set_seed(SEED)
except Exception: pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",       default="data")
    p.add_argument("--epochs",         type=int,   default=150)
    p.add_argument("--batch_size",     type=int,   default=32)
    p.add_argument("--lr",             type=float, default=5e-4)
    p.add_argument("--patience",       type=int,   default=15)
    p.add_argument("--augment_factor", type=int,   default=3,
                   help="Augmented copies per sample (0=off)")
    p.add_argument("--per_exercise",   action="store_true",
                   help="Train one model per exercise for higher accuracy")
    p.add_argument("--exercise",       default=None,
                   help="Train for one specific exercise only")
    p.add_argument("--model_path",     default="outputs/best_model.keras")
    p.add_argument("--scaler_path",    default="scaler.pkl")
    p.add_argument("--output_dir",     default="outputs")
    return p.parse_args()


def plot_history(history, out, tag=""):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training History {tag}", fontweight="bold")
    for ax, m, t in zip(axes, ["loss","accuracy"], ["Loss","Accuracy"]):
        ax.plot(history.history[m],          label=f"Train", lw=2)
        ax.plot(history.history[f"val_{m}"], label=f"Val",   lw=2, ls="--")
        ax.set(title=t, xlabel="Epoch"); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout()
    path = os.path.join(out, f"training_history{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved -> {path}")


def plot_confusion(y_true, y_pred, out, tag=""):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Correct","Incorrect"],
                yticklabels=["Correct","Incorrect"], ax=ax)
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j+.5, i+.72, f"({cm[i,j]/total*100:.1f}%)",
                    ha="center", fontsize=9, color="grey")
    ax.set(title=f"Confusion Matrix{tag}", xlabel="Predicted", ylabel="True")
    plt.tight_layout()
    path = os.path.join(out, f"confusion_matrix{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved -> {path}")


def train_one(data_dir, exercise_filter, model_path, scaler_path,
              output_dir, args, tag=""):
    """Train and evaluate one model (either global or per-exercise)."""

    # ── Data ──────────────────────────────────────────────────────────────────
    X, y, metadata = build_dataset(data_dir,
                                   exercise_filter=exercise_filter,
                                   augment_factor=args.augment_factor)
    if len(np.unique(y)) < 2:
        print(f"  [SKIP] Only one class for {tag} — need both Correct and Incorrect")
        return None

    result = split_and_scale(X, y, metadata)
    X_train, X_val, X_test, y_train, y_val, y_test, scaler, meta_test = result
    save_scaler(scaler, scaler_path)

    y_train_oh = to_categorical(y_train, 2)
    y_val_oh   = to_categorical(y_val,   2)
    y_test_oh  = to_categorical(y_test,  2)

    cw_arr = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw     = {int(c): float(w) for c, w in zip(np.unique(y_train), cw_arr)}
    print(f"  Class weights: {cw}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = compile_model(build_bilstm_model(), args.lr)
    if tag == "":
        model.summary()

    # ── Callbacks ─────────────────────────────────────────────────────────────
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=args.patience,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(model_path, monitor="val_loss",
                        save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=7, min_lr=1e-6, verbose=1),
    ]

    # ── Train ─────────────────────────────────────────────────────────────────
    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=args.epochs, batch_size=args.batch_size,
        class_weight=cw, callbacks=callbacks, verbose=1,
    )

    # Evaluate
    best       = keras_load_model(model_path,
                                  custom_objects={"TemporalAttention":
                                  __import__("model").TemporalAttention})
    metrics    = best.evaluate(X_test, y_test_oh, verbose=0)
    loss, acc  = metrics[0], metrics[1]

    y_pred_prob = best.predict(X_test, verbose=0)
    y_pred      = np.argmax(y_pred_prob, axis=1)

    report = classification_report(y_test, y_pred,
                                   target_names=["Correct","Incorrect"], digits=4)
    print(f"\n" + "="*50)
    print(f"  {tag or 'Global'} Model")
    print(f"  Test Accuracy : {acc*100:.2f}%   Loss: {loss:.4f}")
    print(report)

    rpt_path = os.path.join(output_dir, f"report{tag}.txt")
    with open(rpt_path, "w") as f: f.write(report)

    plot_history(history, output_dir, tag)
    plot_confusion(y_test, y_pred, output_dir, tag)

    # Per-exercise breakdown
    df = pd.DataFrame(meta_test)
    df["y_true"] = y_test; df["y_pred"] = y_pred
    df["ok"]     = (df.y_true == df.y_pred).astype(int)
    acc_ex = df.groupby("exercise")["ok"].mean().sort_values()

    fig, ax = plt.subplots(figsize=(10,5))
    cols = ["#2ecc71" if v>=0.80 else "#e74c3c" for v in acc_ex.values]
    ax.barh(acc_ex.index, acc_ex.values*100, color=cols)
    ax.axvline(80, color="grey", ls="--", lw=1.2)
    for i, v in enumerate(acc_ex.values):
        ax.text(v*100+0.5, i, f"{v*100:.1f}%", va="center", fontsize=9)
    ax.set(xlim=(0,108), xlabel="Accuracy (%)",
           title=f"Per-Exercise Accuracy{tag}")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"per_exercise{tag}.png"),
                dpi=150, bbox_inches="tight"); plt.close()

    return acc


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    if args.per_exercise:
        # Train one model per exercise
        print("\n" + "="*55)
        print("  PER-EXERCISE TRAINING MODE")
        print("="*55)
        exercise_dirs = sorted([
            d for d in os.listdir(args.data_dir)
            if os.path.isdir(os.path.join(args.data_dir, d))
        ])
        results = {}
        for ex in exercise_dirs:
            safe = ex.replace(" ", "_").replace("/","_")
            print(f"\n" + "-"*55)
            print(f"  Training: {ex}")
            print("-"*55)
            mp = os.path.join(args.output_dir, f"model_{safe}.keras")
            sp = os.path.join(args.output_dir, f"scaler_{safe}.pkl")
            acc = train_one(args.data_dir, [ex], mp, sp,
                            args.output_dir, args, tag=f"_{safe}")
            if acc: results[ex] = acc

        print("\n" + "═"*55)
        print("  PER-EXERCISE SUMMARY")
        print("="*55)
        for ex, acc in sorted(results.items(), key=lambda x:-x[1]):
            bar = "#" * int(acc*20)
            print(f"  {ex:<40} {acc*100:5.1f}%  {bar}")
        print(f"\n  Models saved in: {args.output_dir}/")
        print(f"  Use:  python webcam_inference.py --model outputs/model_Deep_Squat.keras "
              f"--scaler outputs/scaler_Deep_Squat.pkl --exercise 'Deep Squat'")

    else:
        # Single global model
        ex_filter = [args.exercise] if args.exercise else None
        print("\n" + "="*55)
        print(f"  GLOBAL MODEL TRAINING  {'(' + args.exercise + ')' if args.exercise else '(all exercises)'}")
        print("="*55)
        train_one(args.data_dir, ex_filter,
                  args.model_path, args.scaler_path,
                  args.output_dir, args)

    print(f"\n  [OK] Done. Outputs in '{args.output_dir}/'")


if __name__ == "__main__":
    main(parse_args())
