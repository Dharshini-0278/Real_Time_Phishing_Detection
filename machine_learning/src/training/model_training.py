def train_model(model, X_train, y_train):
    """
    Train a machine learning classification model.

    Operations:
    - Validate the model and training data.
    - Check feature and target dimensions.
    - Fit the classification model.
    - Display the training summary.

    Parameters:
        model: An initialized classification model.
        X_train: Preprocessed and selected training features.
        y_train: Training target labels.

    Returns:
        The fitted classification model.
    """

    # 1. VALIDATE MODEL
    if not hasattr(model, "fit"):
        raise TypeError(
            "The supplied model must support the fit() method."
        )

    # 2. VALIDATE TRAINING DATA
    if not hasattr(X_train, "shape") or len(X_train.shape) != 2:
        raise ValueError(
            "Training features must be a 2D dataset."
        )

    if X_train.shape[0] == 0 or X_train.shape[1] == 0:
        raise ValueError(
            "Training features cannot be empty."
        )

    if y_train is None or len(y_train) == 0:
        raise ValueError(
            "Training target labels cannot be empty."
        )

    if X_train.shape[0] != len(y_train):
        raise ValueError(
            "Training features and target labels "
            "must contain the same number of records."
        )

    # 3. TRAIN THE MODEL
    model.fit(X_train, y_train)

    # 4. DISPLAY TRAINING SUMMARY
    print("\nMODEL TRAINING COMPLETED")
    print("=" * 35)
    print("Model:", type(model).__name__)
    print("Training records:", X_train.shape[0])
    print("Number of features:", X_train.shape[1])

    return model