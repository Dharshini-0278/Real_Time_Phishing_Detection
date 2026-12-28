from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained classification model
    using unseen test data.

    Returns:
        dict: Evaluation metrics and predictions.
    """

    # GENERATE PREDICTIONS
    y_pred = model.predict(X_test)

    # GENERATE PREDICTED PROBABILITIES
    y_prob = model.predict_proba(X_test)[:, 1]

    # CALCULATE EVALUATION METRICS
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred)
    }

    # DISPLAY RESULTS
    print("MODEL EVALUATION RESULTS")
    print("------------------------")

    for metric, value in metrics.items():
        print(f"{metric}:")
        print(value)

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, y_pred, zero_division=0))

    return metrics, y_pred, y_prob