
import pandas as pd

from src.config import PROCESSED_DATA_DIR


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove unused columns and create additional features
    for phishing detection.

    Returns:
        pd.DataFrame: Processed dataset containing features and label.
    """

    processed_df = df.copy()

    # SEPARATE INPUT FEATURES AND TARGET
    X = processed_df.drop(columns=["label"])
    y = processed_df["label"]

    # REMOVE IDENTIFIER COLUMNS
    identifier_columns = [
        "email_id",
        "sender_email",
        "sender_domain",
        "primary_url"
    ]

    X = X.drop(columns=identifier_columns)

    # REMOVE RAW TIMESTAMP COLUMN
    X = X.drop(columns=["timestamp"])

    # CREATE DOMAIN AGE DIFFERENCE
    X["domain_age_difference"] = (
        X["sender_domain_age_days"] -
        X["url_domain_age_days"]
    )

    # CREATE TOTAL SUSPICIOUS INDICATORS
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

    X["total_suspicious_indicators"] = (
        X[suspicious_columns].astype(int).sum(axis=1)
    )

    # CREATE URL TO BODY LENGTH RATIO
    X["url_to_body_length_ratio"] = (
        X["url_length"] / (X["body_length"] + 1)
    )

    # COMBINE FEATURES AND TARGET
    processed_df = X.copy()
    processed_df["label"] = y

    # SAVE PROCESSED DATASET
    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DATA_DIR /
        "phishing_cleaned_feature_engineered.csv"
    )

    processed_df.to_csv(
        output_path,
        index=False
    )

    print("Feature engineering completed successfully.")
    print("Processed dataset shape:", processed_df.shape)
    print("Total input features:", X.shape[1])
    print("Processed dataset saved to:", output_path)

    return processed_df
