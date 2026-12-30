import pandas as pd


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the raw phishing detection dataset before cleaning.

    Checks:
    - Input is a pandas DataFrame.
    - Dataset is not empty.
    - Column names are unique.
    - Target column exists.
    - Target column contains no missing values.
    - Target values are restricted to 0 and 1.
    - Duplicate records are identified and reported.

    Returns:
        pd.DataFrame: Validated dataset.
    """

    # 1. CHECK INPUT DATA TYPE
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input data must be a pandas DataFrame."
        )

    # 2. CHECK WHETHER DATASET IS EMPTY
    if df.empty:
        raise ValueError(
            "The input dataset is empty."
        )

    # 3. CHECK DUPLICATE COLUMN NAMES
    if df.columns.duplicated().any():
        duplicate_columns = (
            df.columns[df.columns.duplicated()].tolist()
        )

        raise ValueError(
            f"Duplicate column names found: {duplicate_columns}"
        )

    # 4. CHECK TARGET COLUMN
    if "label" not in df.columns:
        raise ValueError(
            "Required target column 'label' is missing."
        )

    # 5. CHECK MISSING TARGET VALUES
    if df["label"].isna().any():
        raise ValueError(
            "Target column contains missing values."
        )

    # 6. CHECK VALID TARGET LABELS
    if not df["label"].isin([0, 1]).all():
        raise ValueError(
            "Target column must contain only 0 and 1."
        )

    # 7. IDENTIFY DUPLICATE RECORDS
    duplicate_count = df.duplicated().sum()

    # 8. DISPLAY VALIDATION SUMMARY
    print("\nDATA VALIDATION COMPLETED")
    print("=" * 35)

    print("Dataset shape:", df.shape)
    print("Number of records:", len(df))
    print("Number of columns:", len(df.columns))
    print("Missing target values:", df["label"].isna().sum())
    print("Duplicate records identified:", duplicate_count)

    print("\nTarget distribution:")
    print(df["label"].value_counts().sort_index())

    return df