import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = PROJECT_ROOT / os.getenv("DATA_RAW_DIR", "data/raw")
DATA_PROCESSED_DIR = PROJECT_ROOT / os.getenv("DATA_PROCESSED_DIR", "data/processed")
MODELS_DIR = PROJECT_ROOT / os.getenv("MODELS_DIR", "models")
REPORTS_DIR = PROJECT_ROOT / os.getenv("REPORTS_DIR", "reports")
JD_DIR = PROJECT_ROOT / os.getenv("JD_DIR","data/jd")
INCOMING_DATA_DIR = PROJECT_ROOT / os.getenv("INCOMING_DATA_DIR", "data/incoming")

# Safety checks (fail fast)
for path in [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, JD_DIR, INCOMING_DATA_DIR]:
    if not path.exists():
        raise FileNotFoundError(f"Required path does not exist: {path}")
