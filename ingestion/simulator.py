import paho.mqtt.client as mqtt
import time
import json
import random
from datetime import datetime, timedelta
from settings import get_env, get_int

# --- Configuration ---
BROKER = get_env("MQTT_BROKER", "localhost")
PORT = get_int("MQTT_PORT", 1883)
TOPIC = get_env("MQTT_TOPIC", "factory/machine1")

# Initialize and connect MQTT client
client = mqtt.Client()
client.connect(BROKER, PORT, 60)

print("Industrial Medium Machine Simulator Started (2-Year Accelerated Mode)")

# Simulation timeframe
START_DATE = datetime(2028, 1, 1)
END_DATE = datetime(2029, 1, 1)

# Controls for simulation speed and physical constants
SIMULATION_SPEED_HOURS = 1
SLEEP_TIME = 0.01
RATED_POWER_KW = 20.0
machine_health = 1.0
degradation_rate = 0.003

simulated_time = START_DATE

while simulated_time < END_DATE:
    # Extract temporal features for logic
    hour = simulated_time.hour
    month = simulated_time.month
    day_of_week = simulated_time.weekday()

    # ---------------- SEASONAL FACTOR ----------------
    # Adjusts baseline behavior based on time of year
    if month in [12, 1, 2]:
        seasonal_factor = -0.05
    elif month in [3, 4, 5, 6]:
        seasonal_factor = 0.15
    elif month in [7, 8, 9]:
        seasonal_factor = 0.08
    else:
        seasonal_factor = 0.0

    # ---------------- LOAD MODEL ----------------
    # Simulates industrial shifts: High load during day, low at night/weekends
    load_percent = 30

    if day_of_week < 5:  # Weekdays
        if 6 <= hour < 9:
            load_percent = 50 + (hour - 6) * 10
        elif 9 <= hour < 12:
            load_percent = 85
        elif 12 <= hour < 13:
            load_percent = 65
        elif 13 <= hour < 17:
            load_percent = 80
        elif 17 <= hour < 20:
            load_percent = 45
        else:
            load_percent = 30
    else:  # Weekends
        load_percent = 40

    load_percent += seasonal_factor * 100
    load_percent += random.uniform(-5, 5)
    load_percent = max(10, min(100, load_percent))

    # ---------------- POWER & ENERGY ----------------
    # Calculate electrical metrics with slight random noise
    power_kw = (load_percent / 100) * RATED_POWER_KW
    power_kw += random.uniform(-0.5, 0.5)
    energy_kwh = power_kw

    # ---------------- DEGRADATION ----------------
    # Wear and tear reduces health; higher load accelerates degradation
    machine_health -= degradation_rate * (load_percent / 100)

    # Vibration increases as machine health declines
    vibration_mm_s = 1.5 + (1 - machine_health) * 6
    vibration_mm_s += random.uniform(0, 0.2)

    # Temperature derived from load, vibration, and environment
    temperature_c = 35 + (load_percent * 0.4) + (vibration_mm_s * 2)
    temperature_c += seasonal_factor * 10
    temperature_c += random.uniform(-2, 2)

    # Check for failure threshold and reset health if failed
    failure = 0
    if machine_health <= 0.2:
        failure = 1
        machine_health = 1.0

    # ---------------- PUBLISH DATA ----------------
    payload = {
        "time_stamp": simulated_time.isoformat(),
        "power_kw": round(power_kw, 2),
        "energy_kwh": round(energy_kwh, 3),
        "temperature_c": round(temperature_c, 2),
        "vibration_mm_s": round(vibration_mm_s, 3),
        "load_percent": round(load_percent, 2),
        "machine_health": round(machine_health, 3),
        "failure": failure
    }

    client.publish(TOPIC, json.dumps(payload))

    # Advance the simulated clock and pause for real-time pacing
    simulated_time += timedelta(hours=SIMULATION_SPEED_HOURS)
    time.sleep(SLEEP_TIME)

print("Simulation Complete")
client.disconnect()
