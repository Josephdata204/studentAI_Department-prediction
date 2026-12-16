"""
Module d'inférence pour la prédiction du département d'un étudiant.
Utilisé par l'application Streamlit (app/streamlit_app.py) et en ligne de commande.
"""

from pathlib import Path
import os
import pickle
import sys
from typing import Dict, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.keras_env import get_keras
from src.preprocessing import TabularStandardScaler, TargetLabelEncoder, transform_single_input

keras = get_keras()
MODELS_DIR = PROJECT_ROOT / "models"


def load_artifacts() -> Tuple[object, TabularStandardScaler, TargetLabelEncoder]:
    model = keras.models.load_model(MODELS_DIR / "best_model.keras")
    with open(MODELS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return model, scaler, label_encoder


def predict_department(
    payload: Dict[str, object],
    model=None,
    scaler: TabularStandardScaler | None = None,
    label_encoder: TargetLabelEncoder | None = None,
) -> Dict[str, object]:
    if model is None or scaler is None or label_encoder is None:
        model, scaler, label_encoder = load_artifacts()

    X_vec = transform_single_input(payload, scaler)
    probs = model.predict(X_vec, verbose=0)[0]
    best_idx = int(np.argmax(probs))
    predicted_dept = str(label_encoder.inverse_transform(np.array([best_idx]))[0])

    probabilities = {
        str(cls): float(probs[i]) for i, cls in enumerate(label_encoder.classes_)
    }
    return {
        "predicted_department": predicted_dept,
        "confidence": float(probs[best_idx]),
        "probabilities": probabilities,
    }


if __name__ == "__main__":
    sample = {
        "Age": 21,
        "Gender": "Female",
        "CGPA": 3.45,
        "Sleep_Duration": 7.2,
        "Study_Hours": 5.5,
        "Social_Media_Hours": 2.5,
        "Physical_Activity": 85,
        "Stress_Level": 4,
        "Depression": False,
    }
    res = predict_department(sample)
    print("Prédiction test :", res)
