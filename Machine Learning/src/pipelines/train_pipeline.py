
import time

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.data.data_loader import load_raw_data
from src.data.data_validation import validate_data
from src.data.data_cleaning import clean_data
from src.features.feature_engineering import engineer_features
from src.data.data_splitter import split_data

from src.preprocessing.preprocessing import (
    create_preprocessor,
    preprocess_data
)

from src.preprocessing.feature_selection import select_features

from src.training.model_training import train_model
from src.training.model_comparison import compare_models
from src.training.model_selection import select_best_model
from src.training.model_evaluation import evaluate_model
from src.training.model_export import export_model

from src.config import RANDOM_STATE


def run_training_pipeline():

    print("\nPHISHING DETECTION TRAINING PIPELINE")
    print("=" * 45)

    # 1. LOAD AND VALIDATE DATA
    raw_df = load_raw_data()
    validated_df = validate_data(raw_df)

    # 2. CLEAN DATA
    cleaned_df = clean_data(validated_df)

    # 3. FEATURE ENGINEERING
    processed_df = engineer_features(cleaned_df)

    # 4. SPLIT DATA
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data(processed_df)

    # 5. PREPROCESS DATA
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

    # 6. SELECT FEATURES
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

    # 7. INITIALIZE CANDIDATE MODELS
    models = {
        "Logistic Regression": LogisticRegression(
            C=0.1,
            solver="liblinear",
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    # 8. TRAIN CANDIDATE MODELS
    trained_models = {}
    training_times = {}

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        start_time = time.perf_counter()

        trained_model = train_model(
            model,
            X_train_selected,
            y_train
        )

        training_times[model_name] = (
            time.perf_counter() - start_time
        )

        trained_models[model_name] = trained_model

    # 9. COMPARE MODELS USING VALIDATION DATA
    comparison_df = compare_models(
        trained_models,
        X_val_selected,
        y_val,
        training_times=training_times
    )

    # 10. SELECT THE BEST MODEL
    best_model_name, best_model = select_best_model(
        trained_models,
        comparison_df
    )

    # 11. EVALUATE THE SELECTED MODEL
    print("\nFINAL MODEL EVALUATION")

    metrics, y_pred, y_prob = evaluate_model(
        best_model,
        X_test_selected,
        y_test
    )

    # 12. EXPORT COMPLETE PIPELINE
    model_pipeline = export_model(
        preprocessor,
        feature_selector,
        best_model
    )

    print("\nTRAINING PIPELINE COMPLETED")
    print("=" * 45)
    print("Selected model:", best_model_name)
    print("Selected features:", len(selected_feature_names))
    print("Model pipeline exported successfully.")

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "comparison_results": comparison_df,
        "evaluation_metrics": metrics,
        "model_pipeline": model_pipeline,
        "selected_feature_names": selected_feature_names
    }


if __name__ == "__main__":
    run_training_pipeline()
