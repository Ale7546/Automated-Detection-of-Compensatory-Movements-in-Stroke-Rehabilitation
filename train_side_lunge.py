"""
Train ONLY the Side Lunge model
"""

import os
import sys
import argparse
import numpy as np

# Add to path
sys.path.insert(0, os.path.dirname(__file__))

from preprocess import build_dataset, split_and_scale, save_scaler
from model import build_bilstm_model, compile_model
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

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

SEED = 42
np.random.seed(SEED)
try: tf.random.set_seed(SEED)
except Exception: pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="Data")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--augment_factor", type=int, default=3)
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    exercise = "Side Lunge"
    safe = exercise.replace(" ", "_").replace("/", "_")
    
    print("\n" + "="*55)
    print(f"  Training: {exercise}")
    print("="*55)
    
    # Build dataset
    print(f"\nLoading data for {exercise}...")
    X, y, metadata = build_dataset(args.data_dir, 
                                   exercise_filter=[exercise],
                                   augment_factor=args.augment_factor)
    
    if len(np.unique(y)) < 2:
        print(f"  [SKIP] Only one class for {exercise} — need both Correct and Incorrect")
        return None
    
    print(f"  Loaded {X.shape[0]} sequences")
    print(f"  Class distribution: {np.bincount(y)}")
    
    # Split and scale
    result = split_and_scale(X, y, metadata)
    X_train, X_val, X_test, y_train, y_val, y_test, scaler, meta_test = result
    
    model_path = os.path.join(args.output_dir, f"model_{safe}.keras")
    scaler_path = os.path.join(args.output_dir, f"scaler_{safe}.pkl")
    save_scaler(scaler, scaler_path)
    print(f"  Scaler saved: {scaler_path}")
    
    # One-hot encode
    y_train_oh = to_categorical(y_train, 2)
    y_val_oh = to_categorical(y_val, 2)
    y_test_oh = to_categorical(y_test, 2)
    
    # Class weights
    cw_arr = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw = {int(c): float(w) for c, w in zip(np.unique(y_train), cw_arr)}
    print(f"  Class weights: {cw}")
    
    # Build model
    print(f"\nBuilding model...")
    model = compile_model(build_bilstm_model(), args.lr)
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=args.patience,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(model_path, monitor="val_loss",
                        save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=7, min_lr=1e-6, verbose=1),
    ]
    
    # Train
    print(f"\nTraining for {args.epochs} epochs...")
    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=args.epochs, batch_size=args.batch_size,
        class_weight=cw, callbacks=callbacks, verbose=1,
    )
    
    # Evaluate
    print(f"\n{'='*50}")
    print(f"  Evaluating on test set...")
    best = keras_load_model(model_path,
                           custom_objects={"TemporalAttention":
                           __import__("model").TemporalAttention})
    metrics = best.evaluate(X_test, y_test_oh, verbose=0)
    loss, acc = metrics[0], metrics[1]
    
    y_pred_prob = best.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    
    report = classification_report(y_test, y_pred,
                                   target_names=["Correct", "Incorrect"], digits=4)
    print(f"\n  {exercise} Model")
    print(f"  Test Accuracy : {acc*100:.2f}%   Loss: {loss:.4f}")
    print(report)
    
    # Save report
    rpt_path = os.path.join(args.output_dir, f"report_{safe}.txt")
    with open(rpt_path, "w") as f:
        f.write(f"{exercise} Model\n")
        f.write(f"Test Accuracy: {acc*100:.2f}%\n")
        f.write(f"Loss: {loss:.4f}\n\n")
        f.write(report)
    
    print(f"\n  Model saved: {model_path}")
    print(f"  Scaler saved: {scaler_path}")
    print(f"  Report saved: {rpt_path}")
    print(f"\n{'='*50}")
    
    return acc

if __name__ == "__main__":
    main()
