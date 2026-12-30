import sys
from pathlib import Path

import pandas as pd

# 1. ADD MACHINE LEARNING DIRECTORY TO PYTHON PATH
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from src.config import PROCESSED_DATA_DIR
from src.pipelines.prediction_pipeline import run_prediction_pipeline


def test_prediction_pipeline():

    # 2. LOAD THE PROCESSED DATASET
    dataset_path = (
        PROCESSED_DATA_DIR /
        "phishing_cleaned_feature_engineered.csv"
    )

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    # 3. SEPARATE INPUT FEATURES AND ACTUAL LABEL
    X = df.drop(columns=["label"])
    y = df["label"]

    # 4. SELECT ONE EMAIL RECORD
    email_features = X.iloc[[0]]
    actual_label = int(y.iloc[0])

    # 5. RUN PREDICTION PIPELINE
    result = run_prediction_pipeline(email_features)

    # 6. VERIFY PREDICTION RESULT
    assert isinstance(result, dict)

    assert result["classification"] in [
        "Legitimate",
        "Phishing"
    ]

    assert result["prediction"] in [0, 1]

    assert 0 <= result["phishing_probability"] <= 1

    assert 0 <= result["legitimate_probability"] <= 1

    assert abs(
        result["phishing_probability"]
        + result["legitimate_probability"]
        - 1
    ) < 1e-6

    # 7. DISPLAY ACTUAL AND PREDICTED RESULTS
    print("\nACTUAL RESULT")
    print("=" * 35)

    print("Actual label:", actual_label)

    print(
        "Actual classification:",
        "Phishing" if actual_label == 1 else "Legitimate"
    )

    print("\nPREDICTION VERIFICATION")
    print("=" * 35)

    print("Predicted label:", result["prediction"])

    print(
        "Prediction matches actual label:",
        result["prediction"] == actual_label
    )