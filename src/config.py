from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "raw" / "Books_rating_t.csv"
SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 42

# Les notes vont de 1 à 5
LABELS = [1, 2, 3, 4, 5]
