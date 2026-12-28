
def train_model(model, X_train, y_train):
    """
    Train a machine learning classification model.

    Parameters:
        model: An initialized classification model.
        X_train: Preprocessed and selected training features.
        y_train: Training target labels.

    Returns:
        The fitted classification model.
    """

    model.fit(X_train, y_train)

    print("Model training completed successfully.")
    print("Model:", type(model).__name__)

    return model
