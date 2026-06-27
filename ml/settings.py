import os
from pathlib import Path
from urllib.parse import quote_plus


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


def get_float(name, default):
    return float(get_env(name, default))


def postgres_url():
    explicit_url = get_env("DATABASE_URL")
    if explicit_url:
        return explicit_url

    user = quote_plus(get_env("POSTGRES_USER", "postgres"))
    password = quote_plus(get_env("POSTGRES_PASSWORD", required=True))
    host = get_env("POSTGRES_HOST", "localhost")
    port = get_env("POSTGRES_PORT", "5432")
    database = get_env("POSTGRES_DB", "IoTML")

    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
