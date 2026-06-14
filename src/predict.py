import sys
sys.path.insert(0, ".")
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
from pathlib import Path

MODEL_PATH  = Path("models/digit_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")
META_PATH   = Path("models/model_metadata.json")

def load_artifacts():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    meta   = json.load(open(META_PATH))
    return model, scaler, meta

def predict_digit(pixels: np.ndarray) -> dict:
    model, scaler, meta = load_artifacts()

    # Normalize to 0-255 range
    pixels = pixels.flatten()[:64]
    if len(pixels) < 64:
        pixels = np.pad(pixels, (0, 64 - len(pixels)))

    X = scaler.transform([pixels])
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    top3_idx  = np.argsort(proba)[::-1][:3]
    top3 = [
        {"digit": int(i), "confidence": round(float(proba[i])*100, 1)}
        for i in top3_idx
    ]

    return {
        "predicted_digit": int(pred),
        "confidence":      round(float(proba[pred])*100, 1),
        "top3":            top3,
    }

if __name__ == "__main__":
    sample = np.random.randint(0, 256, 64)
    print(predict_digit(sample))