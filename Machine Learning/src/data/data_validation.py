
import pandas as pd


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the input phishing dataset.

    Checks:
    - Dataset is not empty.
    - Required target column exists.
    - Duplicate records are identified.
    - Target values are valid (0 or 1).

    Returns:
        pd.DataFrame: Validated dataset.
    """

    if df.empty:
        raise ValueError("Dataset is empty.")

    if "label" not in df.columns:
        raise ValueError("Target column 'label' is missing.")

    if df["label"].isna().any():
        raise ValueError("Target column contains missing values.")

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Target column must contain only 0 and 1.")

    print("Data validation completed successfully.")
    print(f"Dataset shape: {df.shape}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    return df
