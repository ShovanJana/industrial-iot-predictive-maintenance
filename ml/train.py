import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from data_loader import load_train_test_data
from settings import get_env

# MLflow ADDED
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri(get_env("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
print("Tracking URI:", mlflow.get_tracking_uri())

# CONFIG
# -----------------------------
MODEL_DIR = "ml/models"
ARTIFACT_DIR = "ml/artifacts"
TRAIN_DATA_DIR = "ml/data/trainData"
TEST_DATA_DIR = "ml/data/testData"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)
os.makedirs(TRAIN_DATA_DIR, exist_ok=True)
os.makedirs(TEST_DATA_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# MLflow Integrated
mlflow.set_experiment(get_env("MLFLOW_EXPERIMENT_NAME", "predictive_maintenance"))

# LOAD DATA
# -----------------------------
print("Loading data...")
X_train, y_train, X_test, y_test = load_train_test_data()

joblib.dump(X_test, os.path.join(TEST_DATA_DIR, f"X_test_{timestamp}.pkl"))
joblib.dump(y_test, os.path.join(TEST_DATA_DIR, f"y_test_{timestamp}.pkl"))
joblib.dump(X_train, os.path.join(TRAIN_DATA_DIR, f"X_train_{timestamp}.pkl"))
joblib.dump(y_train, os.path.join(TRAIN_DATA_DIR, f"y_train_{timestamp}.pkl"))

X = X_train
y = y_train

print('Training Data Description:')
print(X_train.describe())
TRAIN_COLUMNS = X_train.columns.tolist()
print("Training columns:", TRAIN_COLUMNS)

# -----------------------------
# CLASS WEIGHT
# -----------------------------
neg = (y == 0).sum()
pos = (y == 1).sum()
scale_pos_weight = neg / pos

# -----------------------------
# MODEL BASE
# -----------------------------
model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="aucpr",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    verbosity=1
)

# -----------------------------
# SEARCH SPACE
# -----------------------------
search_space = {
    "n_estimators": Integer(100, 500),
    "max_depth": Integer(3, 8),
    "learning_rate": Real(0.001, 0.2, prior="log-uniform"),
    "subsample": Real(0.6, 1.0),
    "colsample_bytree": Real(0.6, 1.0),
    "min_child_weight": Integer(1, 10)
}

tscv = TimeSeriesSplit(n_splits=5)

# -----------------------------
# BAYES SEARCH
# -----------------------------
opt = BayesSearchCV(
    estimator=model,
    search_spaces=search_space,
    n_iter=30,
    cv=tscv,
    scoring="average_precision",
    n_jobs=-1,
    verbose=1,
    random_state=42,
    return_train_score=True
)


with mlflow.start_run(run_name=f"xgb_bayes_{timestamp}"):

    mlflow.set_tag("stage", "training")
    mlflow.log_param("model_type", "XGBoost")
    mlflow.log_param("cv_splits", 5)
    mlflow.log_param("n_iter", 30)
    mlflow.log_param("scoring", "average_precision")
    mlflow.log_param("scale_pos_weight", float(scale_pos_weight))

    print("Starting Bayesian Hyperparameter Optimization...")
    opt.fit(X, y)

    train_results = pd.DataFrame(opt.cv_results_)
    print(train_results[[
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]].sort_values("rank_test_score").head(10))

    results_path = os.path.join(ARTIFACT_DIR, f"cv_results_{timestamp}.csv")
    train_results.to_csv(results_path, index=False)

    best_model = opt.best_estimator_

    print("Best Parameters:", opt.best_params_)
    print("Best CV PR-AUC:", opt.best_score_)

    mlflow.log_params(opt.best_params_)
    mlflow.log_metric("best_cv_pr_auc", float(opt.best_score_))

    # -----------------------------
    # SAVE MODEL
    # -----------------------------
    model_path = os.path.join(MODEL_DIR, f"xgb_failure_model_{timestamp}.pkl")
    joblib.dump(best_model, model_path)

    metrics = {
        "timestamp": timestamp,
        "best_params": opt.best_params_,
        "best_cv_pr_auc": float(opt.best_score_)
    }

    metrics_path = os.path.join(ARTIFACT_DIR, f"metrics_{timestamp}.json")

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)


    mlflow.log_artifact(results_path)
    mlflow.log_artifact(metrics_path)
    mlflow.log_artifact(model_path)
    #mlflow.sklearn.log_model(best_model, artifact_path="model")

    print(f"Model saved at {model_path}")
    print(f"Metrics saved at {metrics_path}")
    print(f"Test data saved at {TEST_DATA_DIR}")
    print(f"Train data saved at {TRAIN_DATA_DIR}")
    print("Training complete.")
