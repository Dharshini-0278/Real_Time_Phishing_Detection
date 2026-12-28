
import pandas as pd

from src.inference.prediction import predict_email


def run_prediction_pipeline(email_features: pd.DataFrame):
    """
    Run the phishing detection prediction workflow.

    Parameters:
        email_features: Prepared email features in DataFrame format.

    Returns:
        dict: Email classification and prediction probabilities.
    """

    print("\nPHISHING DETECTION PREDICTION")
    print("=" * 35)

    # GENERATE EMAIL CLASSIFICATION
    result = predict_email(email_features)

    # DISPLAY PREDICTION RESULT
    print("Classification:", result["classification"])
    print(
        "Phishing probability:",
        f'{result["phishing_probability"]:.2%}'
    )
    print(
        "Legitimate probability:",
        f'{result["legitimate_probability"]:.2%}'
    )

    return result
