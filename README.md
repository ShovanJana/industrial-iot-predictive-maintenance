# Industrial IoT Predictive Maintenance ML System

## Overview

An end-to-end production-style Industrial IoT + Machine Learning system for:

* Real-time sensor streaming
* Energy monitoring
* Predictive maintenance
* Failure forecasting
* Live dashboard visualization
* ML model deployment via API
* MLOps experiment tracking

The system simulates industrial machine telemetry and predicts equipment failure within the next 24 hours using machine learning.

---

## Key Features

* MQTT-based sensor data streaming
* PostgreSQL storage for telemetry and predictions
* Real-time ML inference using FastAPI
* XGBoost failure prediction model
* Bayesian hyperparameter optimization
* Feature engineering with lag and rolling statistics
* Grafana dashboard for live monitoring
* MLflow for experiment tracking and model versioning

---

## Tech Stack

**Streaming & Data**

* MQTT (Mosquitto)
* PostgreSQL

**Machine Learning**

* Python
* XGBoost
* Scikit-learn
* Bayesian Optimization

**Serving**

* FastAPI

**Visualization**

* Grafana / Streamlit

**MLOps**

* MLflow

---

## Architecture

Simulator → MQTT → Subscriber → PostgreSQL → Feature Engineering → XGBoost Model → FastAPI → Prediction Logs → Dashboard

---

## ML Problem

### Classification

Predict whether machine failure will occur in the next **24 hours**.

### Features

* power_kw
* energy_kwh
* temperature_c
* vibration_mm_s
* load_percent
* vibration_lag_1
* vibration_lag_24
* vibration_24h_avg

---

## Model Performance

Test Performance:

* ROC-AUC: 0.9985
* PR-AUC: 0.9593
* Recall: 95%
* Precision: 86%

Confusion Matrix:

[[4194, 29],
[9, 183]]

---

## Future Improvements

* Dockerized deployment
* Cloud hosting
* Automated retraining
* Drift detection
* CI/CD pipeline
