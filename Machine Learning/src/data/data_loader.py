
import pandas as pd

from src.config import RAW_DATASET_PATH


def load_raw_data():
    """
    Load the raw phishing detection dataset.

    Returns:
        pd.DataFrame: Raw phishing dataset.
    """
    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATASET_PATH}"
        )

    df = pd.read_csv(RAW_DATASET_PATH)

    print("Raw dataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")

    return df
