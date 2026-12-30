from pathlib import Path


# PROJECT ROOT DIRECTORY
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# MACHINE LEARNING DIRECTORY
ML_ROOT = PROJECT_ROOT / "machine_learning"


# DATA DIRECTORIES
DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Retained for compatibility with existing project references.
SPLIT_DATA_DIR = DATA_DIR / "split"
SELECTED_DATA_DIR = DATA_DIR / "selected"


# MODEL ARTIFACT DIRECTORY
MODEL_DIR = ML_ROOT / "artifacts" / "production"


# RAW DATASET
RAW_DATASET_PATH = RAW_DATA_DIR / "Cyber_03.csv"


# RANDOM STATE
RANDOM_STATE = 42