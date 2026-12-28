import pandas as pd

from src.training.model_export import load_model


def predict_email(email_features: pd.DataFrame):
    """
    Predict whether an email is legitimate or phishing.

    Parameters:
        email_features: Prepared email features in DataFrame format.

    Returns:
        dict: Predicted class and phishing probability.
    """

    # 1. VALIDATE INPUT TYPE
    if not isinstance(email_features, pd.DataFrame):
        raise TypeError(
            "Email features must be provided as a pandas DataFrame."
        )

    # 2. VALIDATE EMPTY INPUT
    if email_features.empty:
        raise ValueError("Email features cannot be empty.")

    # 3. LOAD THE COMPLETE TRAINED PIPELINE
    model_pipeline = load_model()

    # 4. GET THE EXPECTED FEATURE SCHEMA FROM THE MODEL
    expected_features = list(model_pipeline.feature_names_in_)
    actual_features = list(email_features.columns)

    # 5. CHECK FOR DUPLICATE COLUMN NAMES
    if email_features.columns.duplicated().any():
        raise ValueError(
            "Email features contain duplicate column names."
        )

    # 6. CHECK FOR MISSING FEATURES
    missing_features = [
        feature for feature in expected_features
        if feature not in actual_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # 7. CHECK FOR UNEXPECTED FEATURES
    unexpected_features = [
        feature for feature in actual_features
        if feature not in expected_features
    ]

    if unexpected_features:
        raise ValueError(
            f"Unexpected features: {unexpected_features}"
        )

    # 8. ENSURE THE CORRECT FEATURE ORDER
    email_features = email_features[expected_features]

    # 9. GENERATE PREDICTION
    prediction = model_pipeline.predict(email_features)[0]

    # 10. GET PREDICTION PROBABILITY
    probabilities = model_pipeline.predict_proba(email_features)[0]

    phishing_probability = float(probabilities[1])
    legitimate_probability = float(probabilities[0])

    # 11. CONVERT NUMERIC LABEL INTO CLASS NAME
    classification = (
        "Phishing" if prediction == 1 else "Legitimate"
    )

    # 12. PREPARE PREDICTION RESULT
    result = {
        "classification": classification,
        "prediction": int(prediction),
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability
    }

    return result