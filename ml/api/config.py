try:
    from ml.settings import get_env, get_float
except ModuleNotFoundError:
    from settings import get_env, get_float


MODEL_PATH = get_env("MODEL_PATH", "xgb_failure_model_20260627_185302.pkl")
THRESHOLD = get_float("MODEL_THRESHOLD", 0.8513)
TRAIN_COLUMNS = ['power_kw', 'energy_kwh', 'temperature_c', 'vibration_mm_s', 'load_percent', 'vibration_lag_1', 'vibration_lag_24', 'vibration_24h_avg']
