import pandas as pd

from src.inference.prediction import predict_email


def run_prediction_pipeline(
    email_features: pd.DataFrame
) -> dict:
    """
    Run the phishing detection prediction workflow.

    Operations:
    - Validate input email features.
    - Generate email classification.
    - Display prediction probabilities.
    - Return prediction results.

    Parameters:
        email_features: DataFrame containing engineered
                        email features.

    Returns:
        dict: Email classification and prediction probabilities.
    """

    # 1. VALIDATE INPUT DATA
    if not isinstance(email_features, pd.DataFrame):
        raise TypeError(
            "Email features must be a pandas DataFrame."
        )

    if email_features.empty:
        raise ValueError(
            "Email features cannot be empty."
        )

    # 2. DISPLAY PREDICTION WORKFLOW
    print("\nPHISHING DETECTION PREDICTION")
    print("=" * 35)

    # 3. GENERATE EMAIL CLASSIFICATION
    result = predict_email(email_features)

    # 4. DISPLAY PREDICTION RESULT
    print("\nPREDICTION RESULT")
    print("-" * 25)

    print("Classification:", result["classification"])
    print("Prediction:", result["prediction"])

    print(
        "Phishing probability:",
        f'{result["phishing_probability"]:.2%}'
    )

    print(
        "Legitimate probability:",
        f'{result["legitimate_probability"]:.2%}'
    )

    # 5. RETURN PREDICTION RESULT
    return result