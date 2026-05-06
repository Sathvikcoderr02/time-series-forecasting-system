from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DEFAULT_HORIZON = 8
VALIDATION_HORIZON = 8

# Lag/rolling features requested in assignment.
LAG_WINDOWS = [1, 7, 30]
ROLLING_WINDOW = 4
