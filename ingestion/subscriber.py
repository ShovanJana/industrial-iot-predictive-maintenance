import paho.mqtt.client as mqtt
import psycopg2
import json
import signal
import sys
from settings import get_env, get_int, postgres_config

# --- Configuration ---
BROKER = get_env("MQTT_BROKER", "localhost")
PORT = get_int("MQTT_PORT", 1883)
TOPIC = get_env("MQTT_TOPIC", "factory/machine1")

# Accumulate messages in memory before writing to disk
# This reduces database overhead compared to row-by-row insertion.
BATCH_SIZE = 200
buffer = []

# ---------------- DATABASE CONNECTION ----------------
# Establishes a persistent connection to PostgreSQL
conn = psycopg2.connect(
    **postgres_config()
)
cursor = conn.cursor()

def flush_buffer():
    """Writes all currently buffered messages to the database in one transaction."""
    global buffer
    if buffer:
        # executemany is significantly faster for bulk inserts
        cursor.executemany(
            """
            INSERT INTO machine1_sensor_data 
            (time_stamp, power_kw, energy_kwh, temperature_c, 
             vibration_mm_s, load_percent, machine_health, failure)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            buffer
        )
        conn.commit()  # Save changes to the database
        print(f"Flushed {len(buffer)} records to database.")
        buffer = []    # Clear the memory buffer

def on_connect(client, userdata, flags, rc):
    """Callback triggered when the subscriber successfully connects to the broker."""
    print("Connected to MQTT Broker")
    client.subscribe(TOPIC)

def on_message(client, userdata, msg):
    """Callback triggered every time a new message arrives on the subscribed topic."""
    global buffer
    
    # Parse the incoming JSON string into a Python dictionary
    payload = json.loads(msg.payload.decode())

    # Map the JSON keys to a tuple format expected by the SQL query
    buffer.append((
        payload["time_stamp"],
        payload["power_kw"],
        payload["energy_kwh"],
        payload["temperature_c"],
        payload["vibration_mm_s"],
        payload["load_percent"],
        payload["machine_health"],
        payload["failure"]
    ))

    # Trigger database write only when the threshold is reached
    if len(buffer) >= BATCH_SIZE:
        flush_buffer()

def graceful_shutdown(sig, frame):
    """Ensures no data is lost and connections are closed cleanly when stopping (Ctrl+C)."""
    print("\nShutting down subscriber...")
    flush_buffer()      # Save any remaining data in the buffer
    cursor.close()
    conn.close()
    sys.exit(0)

# Register the shutdown handler for the SIGINT signal (Ctrl+C)
signal.signal(signal.SIGINT, graceful_shutdown)

# ---------------- MQTT CLIENT SETUP ----------------
client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

# Connect and enter an infinite loop to listen for incoming messages
client.connect(BROKER, PORT, 60)
client.loop_forever()
