
import json
import joblib
from pathlib import Path

from audio_features import extract_audio_features

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = PROJECT_DIR / "outputs" / "audio_models" / "svm_audio.pkl"
COLUMNS_PATH = BASE_DIR / "audio_feature_columns.json"

model = joblib.load(MODEL_PATH)

with open(COLUMNS_PATH, "r") as f:
    feature_columns = json.load(f)

def predict_audio(audio_path):
    features = extract_audio_features(audio_path)
    features = features[feature_columns]

    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    names = {0: "Real Audio", 1: "Fake Audio"}

    return {
        "prediction": names[prediction],
        "confidence": float(max(probabilities)),
        "probabilities": {
            "Real Audio": float(probabilities[0]),
            "Fake Audio": float(probabilities[1])
        }
    }
