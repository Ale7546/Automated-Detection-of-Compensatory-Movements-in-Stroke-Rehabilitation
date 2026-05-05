"""
Quick validation script to ensure app.py setup is correct.
Tests imports, file paths, and basic fingerprinting.
"""

import os
import sys
import pickle
from pathlib import Path

# Add project to path
sys.path.insert(0, os.path.dirname(__file__))

def test_imports():
    """Test that all imports work."""
    print("=" * 60)
    print("TEST 1: Imports")
    print("=" * 60)
    
    try:
        from src.ui.config import EXERCISES_CONFIG, FALLBACK_MODELS
        print("✅ src.ui.config imported")
    except ImportError as e:
        print(f"❌ Failed to import config: {e}")
        return False
    
    try:
        from src.core.video_fingerprint import VideoFingerprint
        print("✅ src.core.video_fingerprint imported")
    except ImportError as e:
        print(f"❌ Failed to import fingerprint: {e}")
        return False
    
    return True


def test_file_paths():
    """Test that all required files exist."""
    print("\n" + "=" * 60)
    print("TEST 2: File Paths")
    print("=" * 60)
    
    base_dir = os.path.dirname(__file__)
    
    exercises = ["Deep Squat", "Side Lunge", "Trunk Stability Push-up"]
    all_good = True
    
    for exercise in exercises:
        from src.ui.config import EXERCISES_CONFIG
        cfg = EXERCISES_CONFIG.get(exercise, {})
        
        model_path = os.path.join(base_dir, cfg.get("model", ""))
        scaler_path = os.path.join(base_dir, cfg.get("scaler", ""))
        fp_dir = os.path.join(base_dir, cfg.get("fingerprint_dir", ""))
        
        model_exists = os.path.exists(model_path)
        scaler_exists = os.path.exists(scaler_path)
        fp_exists = os.path.exists(fp_dir)
        
        status = "✅" if (model_exists and scaler_exists and fp_exists) else "❌"
        print(f"{status} {exercise}")
        
        if not model_exists:
            print(f"   ❌ Model missing: {model_path}")
            all_good = False
        if not scaler_exists:
            print(f"   ❌ Scaler missing: {scaler_path}")
            all_good = False
        if not fp_exists:
            print(f"   ❌ Fingerprints missing: {fp_dir}")
            all_good = False
    
    return all_good


def test_fingerprints():
    """Test that fingerprints exist and are valid."""
    print("\n" + "=" * 60)
    print("TEST 3: Fingerprint Files")
    print("=" * 60)
    
    base_dir = os.path.dirname(__file__)
    fp_dirs = {
        "Deep Squat": "outputs/fingerprints/Deep_Squat",
        "Side Lunge": "outputs/fingerprints/Side_Lunge",
        "Trunk Stability Push-up": "outputs/fingerprints/Trunk_Stability_Push_up",
    }
    
    all_good = True
    for exercise, fp_dir in fp_dirs.items():
        fp_path = os.path.join(base_dir, fp_dir)
        if not os.path.exists(fp_path):
            print(f"❌ {exercise}: fingerprint dir not found")
            all_good = False
            continue
        
        pkl_files = [f for f in os.listdir(fp_path) if f.endswith(".pkl")]
        if pkl_files:
            print(f"✅ {exercise}: {len(pkl_files)} fingerprint(s)")
            for f in pkl_files:
                fpath = os.path.join(fp_path, f)
                try:
                    with open(fpath, "rb") as file:
                        data = pickle.load(file)
                    if "hash" in data and "mean_pose" in data:
                        print(f"   ✅ {f} (valid)")
                    else:
                        print(f"   ⚠️ {f} (missing keys)")
                except Exception as e:
                    print(f"   ❌ {f} (error: {e})")
                    all_good = False
        else:
            print(f"❌ {exercise}: no fingerprint files")
            all_good = False
    
    return all_good


def test_config():
    """Test that config is properly set up."""
    print("\n" + "=" * 60)
    print("TEST 4: Configuration")
    print("=" * 60)
    
    try:
        from src.ui.config import (
            EXERCISES_CONFIG, 
            FALLBACK_MODELS,
            INFERENCE_SETTINGS,
            FINGERPRINT_SETTINGS,
        )
        
        print(f"✅ Exercises configured: {len(EXERCISES_CONFIG)}")
        for ex in EXERCISES_CONFIG:
            print(f"   - {ex}")
        
        print(f"✅ Fallback models: {FALLBACK_MODELS.get('model', 'N/A').split('/')[-1]}")
        print(f"✅ Confidence threshold: {INFERENCE_SETTINGS.get('confidence_threshold', 'N/A')}")
        print(f"✅ Fingerprint threshold: {FINGERPRINT_SETTINGS.get('similarity_threshold', 'N/A')}")
        
        return True
    except Exception as e:
        print(f"❌ Config error: {e}")
        return False


def main():
    """Run all tests."""
    print("\n" + "█" * 60)
    print("█" + " " * 58 + "█")
    print("█" + "  EXERCISE FORM ANALYZER - APP SETUP VERIFICATION".center(58) + "█")
    print("█" + " " * 58 + "█")
    print("█" * 60 + "\n")
    
    results = []
    results.append(("Imports", test_imports()))
    results.append(("File Paths", test_file_paths()))
    results.append(("Fingerprints", test_fingerprints()))
    results.append(("Configuration", test_config()))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
    
    all_pass = all(r[1] for r in results)
    
    print("\n" + "=" * 60)
    if all_pass:
        print("✅ ALL TESTS PASSED - App is ready!")
        print("\nNext step: Run the app with:")
        print("  python -m streamlit run app.py")
    else:
        print("❌ SOME TESTS FAILED - Check errors above")
    print("=" * 60 + "\n")
    
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
