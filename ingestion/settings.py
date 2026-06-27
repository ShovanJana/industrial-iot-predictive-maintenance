import os
from pathlib import Path


def _load_env_file():
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()


def get_env(name, default=None, required=False):
    value = os.getenv(name, default)
    if required and (value is None or value == ""):
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def get_int(name, default):
    return int(get_env(name, default))


def postgres_config():
    return {
        "host": get_env("POSTGRES_HOST", "localhost"),
        "database": get_env("POSTGRES_DB", "IoTML"),
        "user": get_env("POSTGRES_USER", "postgres"),
        "password": get_env("POSTGRES_PASSWORD", required=True),
    }
