from pydantic import BaseModel

"""TRAIN_COLUMNS = ['power_kw', 'energy_kwh', 'temperature_c', 'vibration_mm_s', 
'load_percent', 'vibration_lag_1', 'vibration_lag_24', 'vibration_24h_avg']"""

class SensorData(BaseModel):
    power_kw: float
    energy_kwh: float
    temperature_c: float
    vibration_mm_s: float
    load_percent: float
    vibration_lag_1: float
    vibration_lag_24: float
    vibration_24h_avg: float