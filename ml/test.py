import os
import pandas as pd
import joblib
import json
import numpy as np
from sklearn.metrics import precision_recall_curve
from api.config import MODEL_PATH as model_path
from settings import get_env

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# MLflow 
import mlflow
mlflow.set_tracking_uri(get_env("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
print("Tracking URI:", mlflow.get_tracking_uri())

def get_risk_level(prob, thresh):
    if prob >= thresh:
        return "HIGH_RISK!! Immediate Action Required"
    elif prob >= thresh * 0.5:
        return "MEDIUM_RISK: Monitor Closely"
    else:
        return "LOW_RISK: Normal Operation"

# -----------------------------
# CONFIG
# -----------------------------
MODEL_DIR = "ml/models"
TEST_DATA_DIR = "ml/data/testData"
RESULTS_DIR = "ml/results"

os.makedirs(RESULTS_DIR, exist_ok=True)

timestamp = get_env("TEST_RUN_TIMESTAMP") or "20260627_185302"

# MLflow ADDED
mlflow.set_experiment(get_env("MLFLOW_EXPERIMENT_NAME", "predictive_maintenance"))

with mlflow.start_run(run_name=f"xgb_test_{timestamp}"):

    mlflow.set_tag("stage", "testing")
    mlflow.set_tag("model_timestamp", timestamp)

    # -----------------------------
    # LOAD MODEL
    # -----------------------------
    #model_path = os.path.join(MODEL_DIR, f"xgb_failure_model_{timestamp}.pkl")
    model = joblib.load(model_path)

    print(f"Loaded model: {model_path}")

    # -----------------------------
    # LOAD TEST DATA
    # -----------------------------
    X_test_path = os.path.join(TEST_DATA_DIR, f"X_test_{timestamp}.pkl")
    y_test_path = os.path.join(TEST_DATA_DIR, f"y_test_{timestamp}.pkl")

    X_test = joblib.load(X_test_path)
    y_test = joblib.load(y_test_path)

    print(f"Loaded test data for timestamp: {timestamp}")
    print("Test shape:", X_test.shape)

    # -----------------------------
    # PREDICTIONS
    # -----------------------------
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # -----------------------------
    # METRICS
    # -----------------------------
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

    print("ROC-AUC:", roc_auc)
    print("PR-AUC:", pr_auc)

    mlflow.log_metric("test_roc_auc", float(roc_auc))
    mlflow.log_metric("test_pr_auc", float(pr_auc))

    target_recall = 0.95
    valid = recall[:-1] >= target_recall

    if not np.any(valid):
        print(f"No Threshold satisfies Greater Than Target Recall {target_recall}. Using default 0.5 threshold.")
        print("\n===== TEST METRICS (Probability 0.5) =====")

        print("\nClassification Report (Default 0.5 Probability Threshold):")
        cr = classification_report(y_test, y_pred)
        cr_dict = classification_report(y_test, y_pred, output_dict=True)
        print(cr)

        print("\nConfusion Matrix (Default 0.5 Probability Threshold):")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)

        best_threshold = 0.5
        y_pred_custom = y_pred
        risk_levels = [get_risk_level(p, best_threshold) for p in y_proba]

    else:
        idx = np.where(valid)[0][-1]
        best_threshold = thresholds[idx]
        print(f"\nBest Threshold for Recall >= {target_recall}: {best_threshold:.4f}")
        y_pred_custom = (y_proba >= best_threshold).astype(int)

        risk_levels = [get_risk_level(p, best_threshold) for p in y_proba]

        print(f"\n===== CUSTOM THRESHOLD RESULTS (Threshold: {best_threshold:.4f}) =====")
        print("\nClassification Report:")
        cr = classification_report(y_test, y_pred_custom)
        cr_dict = classification_report(y_test, y_pred_custom, output_dict=True)
        print(cr)

        print("Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred_custom)
        print(cm)

    mlflow.log_metric("best_threshold", float(best_threshold))
    mlflow.log_metric("failure_precision", cr_dict["1.0"]["precision"])
    mlflow.log_metric("failure_recall", cr_dict["1.0"]["recall"])
    mlflow.log_metric("failure_f1", cr_dict["1.0"]["f1-score"])

    # -----------------------------
    # SAVE RESULTS
    # -----------------------------
    result_metrics = {
        "timestamp": timestamp,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "threshold": float(best_threshold),
        "confusion_matrix": cm.tolist(),
        "classification_report": cr
    }

    results_metrics_path = os.path.join(RESULTS_DIR, f"test_results_{timestamp}.json")

    with open(results_metrics_path, "w") as f:
        json.dump(result_metrics, f, indent=4)

    results_df = pd.DataFrame({
        "probability": y_proba,
        "prediction": y_pred_custom,
        "actual": y_test.values,
        "risk_level": risk_levels
    })

    detailed_results_path = f"{RESULTS_DIR}/detailed_results_{timestamp}.csv"
    results_df.to_csv(detailed_results_path, index=False)

    mlflow.log_artifact(results_metrics_path)
    mlflow.log_artifact(detailed_results_path)

    print(f"\nResults saved. Metrics at {results_metrics_path} and detailed results at {detailed_results_path}")
    print("Testing complete.")
