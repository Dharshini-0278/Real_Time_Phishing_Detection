import pandas as pd

from src.training.model_export import load_model


def predict_email(email_features: pd.DataFrame) -> dict:
    """
    Predict whether an email is legitimate or phishing.

    Operations:
    - Validate input email features.
    - Load the complete trained ML pipeline.
    - Check required and unexpected features.
    - Arrange features in the expected order.
    - Generate email classification.
    - Calculate prediction probabilities.
    - Return the prediction result.

    Parameters:
        email_features: DataFrame containing the 43
                        engineered input features for one email.

    Returns:
        dict: Classification and prediction probabilities.
    """

    # 1. VALIDATE INPUT TYPE
    if not isinstance(email_features, pd.DataFrame):
        raise TypeError(
            "Email features must be provided as a pandas DataFrame."
        )

    # 2. VALIDATE EMPTY INPUT
    if email_features.empty:
        raise ValueError(
            "Email features cannot be empty."
        )

    # 3. CHECK ONE EMAIL RECORD
    if len(email_features) != 1:
        raise ValueError(
            "Prediction must be performed on one email record at a time."
        )

    # 4. CHECK DUPLICATE COLUMN NAMES
    if email_features.columns.duplicated().any():
        raise ValueError(
            "Email features contain duplicate column names."
        )

    # 5. LOAD THE COMPLETE TRAINED PIPELINE
    model_pipeline = load_model()

    # 6. VALIDATE LOADED PIPELINE
    if not hasattr(model_pipeline, "feature_names_in_"):
        raise ValueError(
            "The loaded model does not contain expected input feature names."
        )

    if not hasattr(model_pipeline, "predict_proba"):
        raise ValueError(
            "The loaded model does not support probability predictions."
        )

    # 7. GET EXPECTED INPUT FEATURE NAMES
    expected_features = list(
        model_pipeline.feature_names_in_
    )

    actual_features = list(email_features.columns)

    # 8. CHECK FOR MISSING FEATURES
    missing_features = [
        feature
        for feature in expected_features
        if feature not in actual_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # 9. CHECK FOR UNEXPECTED FEATURES
    unexpected_features = [
        feature
        for feature in actual_features
        if feature not in expected_features
    ]

    if unexpected_features:
        raise ValueError(
            f"Unexpected features: {unexpected_features}"
        )

    # 10. ENSURE CORRECT FEATURE ORDER
    email_features = email_features[expected_features]

    # 11. GENERATE PREDICTION
    prediction = model_pipeline.predict(
        email_features
    )[0]

    # 12. GET PREDICTION PROBABILITIES
    probabilities = model_pipeline.predict_proba(
        email_features
    )[0]

    # 13. MAP PROBABILITIES TO CLASS LABELS
    classes = list(
        model_pipeline.named_steps["classifier"].classes_
    )

    if 0 not in classes or 1 not in classes:
        raise ValueError(
            "The trained classifier must contain both "
            "legitimate (0) and phishing (1) classes."
        )

    legitimate_probability = float(
        probabilities[classes.index(0)]
    )

    phishing_probability = float(
        probabilities[classes.index(1)]
    )

    # 14. CONVERT NUMERIC LABEL INTO CLASS NAME
    if prediction == 1:
        classification = "Phishing"

    elif prediction == 0:
        classification = "Legitimate"

    else:
        raise ValueError(
            f"Unexpected prediction label: {prediction}"
        )

    # 15. PREPARE PREDICTION RESULT
    result = {
        "classification": classification,
        "prediction": int(prediction),
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability
    }

    return result