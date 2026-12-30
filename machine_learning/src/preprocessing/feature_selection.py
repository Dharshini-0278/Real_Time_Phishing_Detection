
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel


def select_features(
    X_train,
    X_val,
    X_test,
    y_train,
    preprocessor
):
    """
    Select important features using Random Forest.

    Operations:
    - Validate the processed datasets.
    - Check feature dimensions.
    - Initialize a Random Forest feature selector.
    - Fit the selector using training data only.
    - Transform training, validation and test data.
    - Retrieve the selected feature names.

    Returns:
        tuple: Selected training, validation and test datasets,
               selected feature names, and fitted selector.
    """

    # 1. VALIDATE INPUT DATASETS
    datasets = {
        "Training": X_train,
        "Validation": X_val,
        "Test": X_test
    }

    for name, dataset in datasets.items():

        if not hasattr(dataset, "shape") or len(dataset.shape) != 2:
            raise TypeError(
                f"{name} data must be a two-dimensional array."
            )

        if dataset.shape[0] == 0 or dataset.shape[1] == 0:
            raise ValueError(
                f"{name} dataset is empty."
            )

    # 2. CHECK FEATURE DIMENSIONS
    if not (
        X_train.shape[1]
        == X_val.shape[1]
        == X_test.shape[1]
    ):
        raise ValueError(
            "Training, validation and test datasets "
            "must have the same number of features."
        )

    # 3. VALIDATE TARGET
    if len(y_train) != X_train.shape[0]:
        raise ValueError(
            "Training features and target have different row counts."
        )

    # 4. INITIALIZE RANDOM FOREST FEATURE SELECTOR
    random_forest = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    feature_selector = SelectFromModel(
        estimator=random_forest,
        threshold="median"
    )

    # 5. FIT SELECTOR USING TRAINING DATA ONLY
    feature_selector.fit(
        X_train,
        y_train
    )

    # 6. TRANSFORM ALL DATASETS
    X_train_selected = feature_selector.transform(X_train)
    X_val_selected = feature_selector.transform(X_val)
    X_test_selected = feature_selector.transform(X_test)

    # 7. RETRIEVE SELECTED FEATURE NAMES
    if not hasattr(preprocessor, "get_feature_names_out"):
        raise TypeError(
            "Preprocessor does not support get_feature_names_out()."
        )

    all_feature_names = preprocessor.get_feature_names_out()

    if len(all_feature_names) != X_train.shape[1]:
        raise ValueError(
            "Preprocessed feature names do not match "
            "the number of input features."
        )

    selected_mask = feature_selector.get_support()

    selected_feature_names = all_feature_names[selected_mask].tolist()

    # 8. DISPLAY FEATURE SELECTION SUMMARY
    print("\nFEATURE SELECTION COMPLETED")
    print("=" * 35)

    print("Original feature count:", X_train.shape[1])
    print("Selected feature count:", len(selected_feature_names))

    print("Training selected shape:", X_train_selected.shape)
    print("Validation selected shape:", X_val_selected.shape)
    print("Test selected shape:", X_test_selected.shape)

    # 9. RETURN RESULTS
    return (
        X_train_selected,
        X_val_selected,
        X_test_selected,
        selected_feature_names,
        feature_selector
    )
