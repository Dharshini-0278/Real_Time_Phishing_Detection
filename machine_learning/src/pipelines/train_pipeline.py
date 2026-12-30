
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
    classification_report
)

from src.config import RANDOM_STATE

from src.data.data_loader import load_raw_data
from src.data.data_validation import validate_data
from src.data.data_cleaning import clean_data

from src.features.feature_engineering import engineer_features

from src.preprocessing.preprocessing import (
    create_preprocessor,
    preprocess_data
)

from src.preprocessing.feature_selection import select_features

from src.training.model_training import train_model
from src.training.model_export import export_model


def run_training_pipeline():

    # 1. LOAD RAW DATA
    print("\n" + "=" * 60)
    print("REAL-TIME PHISHING DETECTION - TRAINING PIPELINE")
    print("=" * 60)

    raw_df = load_raw_data()

    # 2. VALIDATE DATA
    validated_df = validate_data(raw_df)

    # 3. CLEAN DATA
    cleaned_df = clean_data(validated_df)

    # 4. FEATURE ENGINEERING
    processed_df = engineer_features(cleaned_df)

    X = processed_df.drop(columns=["label"])
    y = processed_df["label"]

    print("\nFeature Engineering Completed")
    print(f"Input Features: {X.shape[1]}")
    print(f"Dataset Shape: {processed_df.shape}")

    # 5. SPLIT DATA
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    print("\nData Splitting Completed")
    print(f"Training Set:   {X_train.shape}")
    print(f"Validation Set: {X_val.shape}")
    print(f"Testing Set:    {X_test.shape}")

    # 6. PREPROCESS DATA
    preprocessor = create_preprocessor(X_train)

    (
        X_train_processed,
        X_val_processed,
        X_test_processed
    ) = preprocess_data(
        preprocessor,
        X_train,
        X_val,
        X_test
    )

    # 7. SELECT IMPORTANT FEATURES
    (
        X_train_selected,
        X_val_selected,
        X_test_selected,
        selected_feature_names,
        feature_selector
    ) = select_features(
        X_train_processed,
        X_val_processed,
        X_test_processed,
        y_train,
        preprocessor
    )

    print("\nFeature Selection Completed")
    print(f"Selected Features: {len(selected_feature_names)}")

    # 8. DEFINE FINAL LOGISTIC REGRESSION MODEL
    final_model = LogisticRegression(
        C=0.1,
        solver="liblinear",
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    # 9. TRAIN FINAL MODEL
    print("\nTraining Final Model: Logistic Regression...")

    trained_model = train_model(
        final_model,
        X_train_selected,
        y_train
    )

    print("Logistic Regression Training Completed")

    # 10. EVALUATE MODEL USING TEST DATA
    y_test_pred = trained_model.predict(
        X_test_selected
    )

    y_test_prob = trained_model.predict_proba(
        X_test_selected
    )[:, 1]

    test_confusion_matrix = confusion_matrix(
        y_test,
        y_test_pred
    )

    evaluation_metrics = {
        "accuracy": accuracy_score(
            y_test,
            y_test_pred
        ),

        "precision": precision_score(
            y_test,
            y_test_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            y_test_pred,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_test,
            y_test_pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test,
            y_test_prob
        ),

        "log_loss": log_loss(
            y_test,
            y_test_prob
        ),

        "confusion_matrix": test_confusion_matrix
    }

    print("\n" + "=" * 60)
    print("FINAL MODEL EVALUATION - LOGISTIC REGRESSION")
    print("=" * 60)

    for metric_name, metric_value in evaluation_metrics.items():

        if metric_name == "confusion_matrix":
            print(f"\n{metric_name}:")
            print(metric_value)

        else:
            print(f"{metric_name}: {metric_value:.4f}")

    # 11. CLASSIFICATION REPORT
    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_test_pred,
            target_names=[
                "Legitimate",
                "Phishing"
            ],
            zero_division=0
        )
    )

    # 12. PREPARE MODEL METADATA
    additional_metadata = {
        "dataset": {
            "total_records": int(len(processed_df)),
            "input_features": int(X.shape[1])
        },

        "data_split": {
            "training_records": int(len(X_train)),
            "validation_records": int(len(X_val)),
            "testing_records": int(len(X_test))
        },

        "selected_model": "LogisticRegression",

        "feature_selection": {
            "method": "Random Forest with SelectFromModel",
            "threshold": "median",
            "selected_feature_count": int(
                len(selected_feature_names)
            )
        },

        "test_evaluation": {
            "accuracy": float(evaluation_metrics["accuracy"]),
            "precision": float(evaluation_metrics["precision"]),
            "recall": float(evaluation_metrics["recall"]),
            "f1_score": float(evaluation_metrics["f1_score"]),
            "roc_auc": float(evaluation_metrics["roc_auc"]),
            "log_loss": float(evaluation_metrics["log_loss"]),
            "confusion_matrix": test_confusion_matrix.tolist()
        },

        "random_state": RANDOM_STATE
    }

    # 13. EXPORT COMPLETE MODEL PIPELINE
    model_pipeline = export_model(
        preprocessor,
        feature_selector,
        trained_model,
        additional_metadata=additional_metadata
    )

    # 14. RETURN RESULTS
    results = {
        "best_model_name": "Logistic Regression",
        "best_model": trained_model,
        "evaluation_metrics": evaluation_metrics,
        "model_pipeline": model_pipeline,
        "selected_feature_names": selected_feature_names
    }

    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    return results


if __name__ == "__main__":
    results = run_training_pipeline()
