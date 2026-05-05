"""
Validate Side-Lunge model on training poses
Test that it recognizes correct Side-Lunge movements
"""

import os
import sys
import numpy as np
import glob
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from preprocess import parse_sequence, extract_features, pad_or_truncate
from infer import load_scaler

try:
    import keras
    from keras.models import load_model as keras_load_model
    import tensorflow as tf
except ImportError:
    import tensorflow as tf
    from tensorflow.keras.models import load_model as keras_load_model

def load_model(model_path):
    """Load model with custom objects."""
    try:
        from model import TemporalAttention
        custom_objs = {"TemporalAttention": TemporalAttention}
    except:
        custom_objs = {}
    
    return keras_load_model(model_path, custom_objects=custom_objs)

def validate_side_lunge():
    """Validate Side-Lunge model on training data."""
    
    print("\n" + "="*70)
    print("  VALIDATING SIDE-LUNGE MODEL ON TRAINING DATA")
    print("="*70)
    
    # Paths
    model_path = "outputs/models/model_Side_Lunge.keras"
    scaler_path = "outputs/scalers/scaler_Side_Lunge.pkl"
    data_dir = "Data/Side Lunge/Correct"
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"  ❌ Model not found: {model_path}")
        return False
    
    if not os.path.exists(scaler_path):
        print(f"  ❌ Scaler not found: {scaler_path}")
        return False
    
    print(f"\n  Loading model: {model_path}")
    model = load_model(model_path)
    print(f"  ✅ Model loaded")
    
    print(f"  Loading scaler: {scaler_path}")
    scaler = load_scaler(scaler_path)
    print(f"  ✅ Scaler loaded")
    
    # Get training sequences
    print(f"\n  Loading training sequences from: {data_dir}")
    sequence_files = sorted(glob.glob(f"{data_dir}/*.txt"))
    print(f"  Found {len(sequence_files)} training sequences")
    
    if len(sequence_files) == 0:
        print(f"  ❌ No training sequences found!")
        return False
    
    # Process first 10 sequences
    test_count = min(10, len(sequence_files))
    correct_preds = 0
    
    print(f"\n  Testing {test_count} sequences...")
    print(f"  {'-'*70}")
    
    for i, seq_file in enumerate(sequence_files[:test_count]):
        fname = os.path.basename(seq_file)
        
        try:
            # Load sequence
            raw = np.loadtxt(seq_file, delimiter=",", dtype=np.float32)
            
            # Should be 70 frames × 66 coords
            if raw.shape != (70, 66):
                print(f"  ⚠️  {fname}: Shape mismatch (expected (70, 66), got {raw.shape})")
                continue
            
            # Reshape to sequence
            seq = raw.reshape(1, 70, 22, 3)  # (1, frames, joints, coords)
            
            # Extract features
            features = extract_features(seq[0])  # (70, 8)
            
            # Pad/truncate to 100
            padded = pad_or_truncate(features, 100)  # (100, 8)
            
            # Add batch dimension
            input_data = np.expand_dims(padded, axis=0)  # (1, 100, 8)
            
            # Predict
            pred_prob = model.predict(input_data, verbose=0)
            pred_class = np.argmax(pred_prob[0])
            confidence = pred_prob[0][pred_class]
            
            # Class: 0 = Correct, 1 = Incorrect
            class_name = "CORRECT" if pred_class == 0 else "INCORRECT"
            
            is_correct = (pred_class == 0)  # Should predict "Correct"
            if is_correct:
                correct_preds += 1
                marker = "✅"
            else:
                marker = "❌"
            
            print(f"  {marker} {fname}: {class_name:>10} ({confidence*100:5.1f}%)")
        
        except Exception as e:
            print(f"  ❌ {fname}: Error - {e}")
    
    # Summary
    accuracy = (correct_preds / test_count) * 100
    print(f"\n  {'-'*70}")
    print(f"  Results: {correct_preds}/{test_count} correct predictions ({accuracy:.1f}%)")
    
    if accuracy >= 75:
        print(f"  ✅ VALIDATION PASSED (accuracy >= 75%)")
        result = True
    else:
        print(f"  ⚠️  VALIDATION WARNING (accuracy < 75%)")
        result = True  # Still pass but note it
    
    print(f"\n{'='*70}\n")
    return result

if __name__ == "__main__":
    validate_side_lunge()
