"""Shared folders. Update these values here if the project moves."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("ROSSMANN_DATA_DIR", PROJECT_ROOT / "data")).resolve()
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = Path(
    os.getenv("ROSSMANN_PROCESSED_DIR", DATA_DIR / "processed")
).resolve()
REPORTS_DIR = Path(
    os.getenv("ROSSMANN_REPORTS_DIR", PROJECT_ROOT / "reports")
).resolve()
FIGURES_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = Path(
    os.getenv("ROSSMANN_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts" / "model_ready")
).resolve()

TRAIN_RAW = RAW_DIR / "train.csv"
STORE_RAW = RAW_DIR / "store.csv"
TEST_RAW = RAW_DIR / "test.csv"
SAMPLE_SUBMISSION = RAW_DIR / "sample_submission.csv"
TRAIN_MERGED = PROCESSED_DIR / "train_merged.csv"
TEST_MERGED = PROCESSED_DIR / "test_merged.csv"

ML_ARTIFACTS_DIR = Path(
    os.getenv("ROSSMANN_ML_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts" / "ml")
).resolve()
