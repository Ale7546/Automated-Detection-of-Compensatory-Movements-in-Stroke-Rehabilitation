"""
infer.py
========
Inference on a single .txt file or a directory of .txt files.

Usage
-----
# Single file
python infer.py --model best_model.keras \
                --scaler scaler.pkl       \
                --input  patient_01.txt

# Directory
python infer.py --model best_model.keras \
                --scaler scaler.pkl       \
                --input  /path/to/new_sequences/
"""

import os
import argparse
import glob
import numpy as np
import tensorflow as tf

from preprocess import parse_sequence, extract_features, pad_or_truncate, load_scaler

CLASS_NAMES = {0: "Correct", 1: "Incorrect / Compensatory"}


def predict_sequence(model, scaler, filepath: str) -> dict:
    """Run inference on a single .txt sequence file."""
    coords   = parse_sequence(filepath)           # (T, 22, 3)
    features = extract_features(coords)           # (T, 8)
    padded   = pad_or_truncate(features)          # (100, 8)

    # Scale using the training-time scaler
    flat     = scaler.transform(padded.reshape(-1, 8))
    scaled   = flat.reshape(1, 100, 8).astype(np.float32)

    probs    = model.predict(scaled, verbose=0)[0]  # (2,)
    cls_idx  = int(np.argmax(probs))

    return {
        "file"           : os.path.basename(filepath),
        "prediction"     : CLASS_NAMES[cls_idx],
        "class_index"    : cls_idx,
        "prob_correct"   : float(probs[0]),
        "prob_incorrect" : float(probs[1]),
        "confidence"     : float(probs[cls_idx]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  required=True,  help="Path to saved .keras model")
    parser.add_argument("--scaler", required=True,  help="Path to scaler.pkl")
    parser.add_argument("--input",  required=True,  help="Single .txt file or directory")
    args = parser.parse_args()

    # Load model with custom objects for TemporalAttention layer
    try:
        from model import TemporalAttention
        custom_objs = {"TemporalAttention": TemporalAttention}
    except:
        custom_objs = {}
    
    model  = tf.keras.models.load_model(args.model, custom_objects=custom_objs)
    scaler = load_scaler(args.scaler)

    if os.path.isfile(args.input):
        files = [args.input]
    elif os.path.isdir(args.input):
        files = glob.glob(os.path.join(args.input, "**", "*.txt"), recursive=True)
    else:
        raise FileNotFoundError(f"Not a file or directory: {args.input}")

    print(f"\n{'-'*65}")
    print(f"{'File':<35} {'Prediction':<30} {'Confidence':>10}")
    print(f"{'-'*65}")

    for fp in sorted(files):
        result = predict_sequence(model, scaler, fp)
        print(f"{result['file']:<35} {result['prediction']:<30} "
              f"{result['confidence']*100:>9.1f}%")

    print(f"{'-'*65}\n")


if __name__ == "__main__":
    main()
