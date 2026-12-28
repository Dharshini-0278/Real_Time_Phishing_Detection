
import time
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss
)


def compare_models(
    models,
    X_val,
    y_val,
    training_times=None
):
    """
    Compare trained classification models using validation data.

    Parameters:
        models: Dictionary containing trained models.
        X_val: Validation input features.
        y_val: Validation target labels.
        training_times: Optional dictionary containing
                        the training time of each model.

    Returns:
        pd.DataFrame: Model comparison results.
    """

    if training_times is None:
        training_times = {}

    comparison_results = []

    for model_name, model in models.items():

        # GENERATE VALIDATION PREDICTIONS
        start_time = time.perf_counter()

        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]

        prediction_time = time.perf_counter() - start_time

        # CALCULATE PERFORMANCE METRICS
        results = {
            "Model": model_name,

            "Accuracy": accuracy_score(
                y_val, y_pred
            ),

            "Precision": precision_score(
                y_val,
                y_pred,
                zero_division=0
            ),

            "Recall": recall_score(
                y_val,
                y_pred,
                zero_division=0
            ),

            "F1 Score": f1_score(
                y_val,
                y_pred,
                zero_division=0
            ),

            "ROC AUC": roc_auc_score(
                y_val,
                y_prob
            ),

            "Log Loss": log_loss(
                y_val,
                y_prob
            ),

            "Training Time (seconds)": training_times.get(
                model_name
            ),

            "Prediction Time (seconds)": prediction_time
        }

        comparison_results.append(results)

    # CREATE MODEL COMPARISON TABLE
    comparison_df = pd.DataFrame(
        comparison_results
    )

    # SORT MODELS BY F1 SCORE
    comparison_df = comparison_df.sort_values(
        by="F1 Score",
        ascending=False
    ).reset_index(drop=True)

    # DISPLAY COMPARISON RESULTS
    print("MODEL COMPARISON RESULTS")
    print("------------------------")
    print(comparison_df)

    return comparison_df
