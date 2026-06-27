from fastapi import FastAPI
from .schema import SensorData
from .model import predict

app = FastAPI(title="Industrial IoT ML API")
#http://127.0.0.1:8000/docs

@app.get("/")
def home():
    return {"message": "API is running"}

@app.post("/predict")
def predict_failure(data: SensorData):
    result = predict(data.dict())
    return result