
import pandas as pd

from src.config import CLEANED_DATA_DIR


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw phishing detection dataset.

    Operations:
    - Convert timestamp to datetime.
    - Remove brand_name_in_body.
    - Remove url_domain_alexa_rank.
    - Save the cleaned dataset.

    Returns:
        pd.DataFrame: Cleaned dataset.
    """

    required_columns = [
        "timestamp",
        "brand_name_in_body",
        "url_domain_alexa_rank"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    cleaned_df = df.copy()

    # CONVERT TIMESTAMP TO DATETIME
    cleaned_df["timestamp"] = pd.to_datetime(
        cleaned_df["timestamp"]
    )

    # REMOVE HIGH-MISSING-VALUE COLUMN
    cleaned_df = cleaned_df.drop(
        columns=["brand_name_in_body"]
    )

    # REMOVE RETIRED ALEXA RANK FEATURE
    cleaned_df = cleaned_df.drop(
        columns=["url_domain_alexa_rank"]
    )

    # SAVE CLEANED DATASET
    CLEANED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = CLEANED_DATA_DIR / "cleaned_data.csv"

    cleaned_df.to_csv(
        output_path,
        index=False
    )

    print("Data cleaning completed successfully.")
    print("Cleaned dataset shape:", cleaned_df.shape)
    print("Cleaned dataset saved to:", output_path)

    return cleaned_df
