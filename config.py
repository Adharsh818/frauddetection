import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --- Paths ---
DB_PATH = BASE_DIR / "database" / "claude.db"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# --- Model Settings ---
FRAUD_THRESHOLD = 0.5
DRIFT_ACCURACY_THRESHOLD = 0.85
RETRAIN_WINDOW_SIZE = 500
N_ESTIMATORS = 100
RANDOM_STATE = 42

# --- Security ---
JWT_SECRET = "claude_secure_jwt_secret_2024_do_not_expose"
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_MINUTES = 60
DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASS = "admin"

# --- Simulation ---
NODE_IDS = ["Node_A", "Node_B", "Node_C"]
SIMULATION_INTERVAL = 0.5  # seconds between transactions per node

# --- Drift Detection ---
ADWIN_DELTA = 0.002         # ADWIN sensitivity
ROLLING_WINDOW_SIZE = 100   # accuracy rolling window

# --- Logging ---
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_LEVEL = "INFO"
