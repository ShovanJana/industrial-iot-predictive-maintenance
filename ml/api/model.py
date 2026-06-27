import joblib
import numpy as np
from pathlib import Path
from .config import MODEL_PATH, THRESHOLD, TRAIN_COLUMNS

model = joblib.load(MODEL_PATH)


def get_risk_level(prob):
    if prob >= THRESHOLD:
        return "HIGH_RISK"
    elif prob >= THRESHOLD * 0.7:
        return "MEDIUM_RISK"
    else:
        return "LOW_RISK"


def get_action(risk):
    if risk == "HIGH_RISK":
        return "Immediate maintenance"
    elif risk == "MEDIUM_RISK":
        return "Schedule inspection"
    else:
        return "Normal operation"


def predict(data: dict):
    features = np.array([[data[col] for col in TRAIN_COLUMNS]])

    prob = model.predict_proba(features)[0][1]
    pred = int(prob >= THRESHOLD)

    risk = get_risk_level(prob)
    action = get_action(risk)

    return {
        "model_version": Path(MODEL_PATH).stem,
        "threshold_used": THRESHOLD,
        "failure_probability": float(prob),
        "prediction": pred,
        "risk_level": risk,
        "action": action
    }