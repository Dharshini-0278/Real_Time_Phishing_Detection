
def select_best_model(models, comparison_df):
    """
    Select the best trained model using validation results.

    Selection priority:
    1. Highest F1 Score.
    2. Lowest Log Loss.
    3. Lowest Training Time.
    4. Lowest Prediction Time.

    Returns:
        tuple: Best model name and fitted model.
    """

    if comparison_df.empty:
        raise ValueError(
            "Model comparison results are empty."
        )

    required_columns = [
        "Model",
        "F1 Score",
        "Log Loss",
        "Training Time (seconds)",
        "Prediction Time (seconds)"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in comparison_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required comparison columns missing: {missing_columns}"
        )

    # SORT MODELS USING SELECTION PRIORITIES
    sorted_results = comparison_df.sort_values(
        by=[
            "F1 Score",
            "Log Loss",
            "Training Time (seconds)",
            "Prediction Time (seconds)"
        ],
        ascending=[
            False,
            True,
            True,
            True
        ]
    )

    # IDENTIFY THE BEST MODEL
    best_model_name = sorted_results.iloc[0]["Model"]

    if best_model_name not in models:
        raise KeyError(
            f"Trained model not found: {best_model_name}"
        )

    best_model = models[best_model_name]

    print("BEST MODEL SELECTION")
    print("--------------------")
    print("Selected model:", best_model_name)

    return best_model_name, best_model
