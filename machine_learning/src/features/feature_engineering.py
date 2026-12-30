
import pandas as pd

from src.config import PROCESSED_DATA_DIR


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove unused columns and create additional features
    for phishing detection.

    Operations:
    - Validate the input dataset.
    - Check required columns.
    - Validate suspicious indicator values.
    - Separate input features and target.
    - Remove identifier and timestamp columns.
    - Create domain age difference.
    - Calculate total suspicious indicators.
    - Calculate URL-to-body length ratio.
    - Save the processed dataset.

    Returns:
        pd.DataFrame: Feature-engineered dataset with label.
    """

    # 1. VALIDATE INPUT DATA
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input data must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Cannot engineer features from an empty dataset."
        )

    if not df.columns.is_unique:
        raise ValueError(
            "Input dataset contains duplicate column names."
        )

    # 2. CHECK REQUIRED COLUMNS
    required_columns = [
        "label",
        "timestamp",
        "email_id",
        "sender_email",
        "sender_domain",
        "primary_url",
        "sender_domain_age_days",
        "url_domain_age_days",
        "reply_to_mismatch",
        "subject_has_urgency",
        "attachment_has_executable",
        "contains_credential_request",
        "contains_financial_lure",
        "url_has_ip_address",
        "url_contains_brand",
        "page_has_login_form",
        "page_has_favicon_mismatch",
        "url_length",
        "body_length"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # 3. DEFINE SUSPICIOUS INDICATOR COLUMNS
    suspicious_columns = [
        "reply_to_mismatch",
        "subject_has_urgency",
        "attachment_has_executable",
        "contains_credential_request",
        "contains_financial_lure",
        "url_has_ip_address",
        "url_contains_brand",
        "page_has_login_form",
        "page_has_favicon_mismatch"
    ]

    # 4. VALIDATE SUSPICIOUS INDICATOR VALUES
    for column in suspicious_columns:

        if df[column].isna().any():
            raise ValueError(
                f"Suspicious indicator column '{column}' "
                "contains missing values."
            )

        if not df[column].isin([0, 1]).all():
            raise ValueError(
                f"Suspicious indicator column '{column}' "
                "must contain only binary values 0 and 1."
            )

    # 5. SEPARATE INPUT FEATURES AND TARGET
    X = df.drop(columns=["label"]).copy()
    y = df["label"].copy()

    # 6. REMOVE IDENTIFIER COLUMNS
    identifier_columns = [
        "email_id",
        "sender_email",
        "sender_domain",
        "primary_url",
        "timestamp"
    ]

    X = X.drop(columns=identifier_columns)

    # 7. CREATE DOMAIN AGE DIFFERENCE
    X["domain_age_difference"] = (
        X["sender_domain_age_days"]
        - X["url_domain_age_days"]
    )

    # 8. CREATE TOTAL SUSPICIOUS INDICATORS
    X["total_suspicious_indicators"] = (
        X[suspicious_columns]
        .astype(int)
        .sum(axis=1)
    )

    # 9. CREATE URL-TO-BODY LENGTH RATIO
    X["url_to_body_length_ratio"] = (
        X["url_length"] / (X["body_length"] + 1)
    )

    # 10. COMBINE FEATURES AND TARGET
    processed_df = X.copy()
    processed_df["label"] = y

    # 11. SAVE PROCESSED DATASET
    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DATA_DIR
        / "phishing_cleaned_feature_engineered.csv"
    )

    processed_df.to_csv(
        output_path,
        index=False
    )

    # 12. DISPLAY FEATURE ENGINEERING SUMMARY
    print("\nFEATURE ENGINEERING COMPLETED")
    print("=" * 35)

    print("Input dataset shape:", df.shape)
    print("Processed dataset shape:", processed_df.shape)
    print("Number of input features:", X.shape[1])
    print(
        "Target column retained:",
        "label" in processed_df.columns
    )
    print("Processed dataset saved to:", output_path)

    return processed_df
