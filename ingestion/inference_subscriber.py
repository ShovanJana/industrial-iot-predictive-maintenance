import json
import requests
import numpy as np
import paho.mqtt.client as mqtt
import psycopg2

from collections import deque
from settings import get_env, get_int, postgres_config

BROKER = get_env("MQTT_BROKER", "localhost")
PORT = get_int("MQTT_PORT", 1883)
TOPIC = get_env("MQTT_TOPIC", "factory/machine1")

API_URL = get_env("API_URL", "http://127.0.0.1:8000/predict")

# -------------------------
# DATABASE
# -------------------------
conn = psycopg2.connect(
    **postgres_config()
)

cursor = conn.cursor()

# -------------------------
# BUFFER
# -------------------------
vibration_history = deque(maxlen=24)

# -------------------------
# WARM START
# -------------------------
cursor.execute("""
SELECT vibration_mm_s
FROM machine1_sensor_data
ORDER BY time_stamp DESC
LIMIT 24
""")

rows = cursor.fetchall()
rows.reverse()

for row in rows:
    vibration_history.append(row[0])

print(f"Loaded {len(vibration_history)} historical vibration records")


# -------------------------
# MQTT CALLBACKS
# -------------------------
def on_connect(client, userdata, flags, rc):
    print("Connected to MQTT Broker")
    client.subscribe(TOPIC)


def on_message(client, userdata, msg):
    payload = json.loads(msg.payload.decode())

    timestamp = payload["time_stamp"]

    power_kw = payload["power_kw"]
    energy_kwh = payload["energy_kwh"]
    temperature_c = payload["temperature_c"]
    vibration_mm_s = payload["vibration_mm_s"]
    load_percent = payload["load_percent"]

    vibration_history.append(vibration_mm_s)

    if len(vibration_history) < 24:
        print("Waiting for enough history...")
        return

    feature_payload = {
        "power_kw": power_kw,
        "energy_kwh": energy_kwh,
        "temperature_c": temperature_c,
        "vibration_mm_s": vibration_mm_s,
        "load_percent": load_percent,
        "vibration_lag_1": vibration_history[-2],
        "vibration_lag_24": vibration_history[0],
        "vibration_24h_avg": float(np.mean(vibration_history))
    }

    # -------------------------
    # CALL API
    # -------------------------
    print("\nFEATURE PAYLOAD:")
    print(feature_payload)
    response = requests.post(API_URL, json=feature_payload)

    result = response.json()

    probability = result["failure_probability"]
    prediction = result["prediction"]
    risk_level = result["risk_level"]
    action = result["action"]

    print("\n===== PREDICTION =====")
    print(f"Probability: {probability:.4f}")
    print(f"Risk: {risk_level}")
    print(f"Action: {action}")

    if prediction == 1:
        print("FAILURE ALERT!!!")

    # -------------------------
    # STORE PREDICTION
    # -------------------------
    cursor.execute(
        """
        INSERT INTO machine1_predictions
        (time_stamp, failure_probability, prediction, risk_level, action)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (
            timestamp,
            probability,
            prediction,
            risk_level,
            action
        )
    )

    conn.commit()


client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT, 60)

print("Inference Subscriber Running...")
client.loop_forever()
