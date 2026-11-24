from pathlib import Path
import torch

LAB08_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB08_DIR.parent
RESULTS_DIR = LAB08_DIR / "results"
DATA_DIR = REPO_ROOT / "data"
CHECKPOINT_DIR = REPO_ROOT / "results" / "checkpoints"
RANDOM_SEED = 42
CALIBRATION_SIZE = 500
BATCH_SIZE = 128

def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

