
import pandas as pd

from src.config import CLEANED_DATA_DIR


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw phishing email dataset.

    Operations:
    - Validate the input DataFrame.
    - Convert the timestamp column to datetime.
    - Remove unwanted columns when present.
    - Save the cleaned dataset.

    Returns:
        pd.DataFrame: Cleaned phishing email dataset.
    """

    # 1. VALIDATE INPUT DATA
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Input dataset is empty."
        )

    if not df.columns.is_unique:
        raise ValueError(
            "Dataset contains duplicate column names."
        )

    if "timestamp" not in df.columns:
        raise ValueError(
            "Required column 'timestamp' is missing."
        )

    cleaned_df = df.copy()

    # 2. CONVERT TIMESTAMP
    try:
        cleaned_df["timestamp"] = pd.to_datetime(
            cleaned_df["timestamp"],
            errors="raise"
        )
    except (ValueError, TypeError) as error:
        raise ValueError(
            "The timestamp column contains invalid date/time values."
        ) from error

    # 3. REMOVE UNWANTED COLUMNS
    columns_to_drop = [
        "brand_name_in_body",
        "url_domain_alexa_rank"
    ]

    cleaned_df.drop(
        columns=columns_to_drop,
        errors="ignore",
        inplace=True
    )

    # 4. CREATE OUTPUT DIRECTORY
    CLEANED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 5. SAVE CLEANED DATASET
    output_path = CLEANED_DATA_DIR / "cleaned_data.csv"

    cleaned_df.to_csv(
        output_path,
        index=False
    )

    print("\nData Cleaning Completed")
    print("----------------------")
    print(f"Dataset shape: {cleaned_df.shape}")
    print(f"Saved cleaned dataset to: {output_path}")

    return cleaned_df
