import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def create_preprocessor(X_train):
    """
    Create a preprocessing object for numerical and categorical features.

    Numerical features are scaled using StandardScaler.
    Categorical features are encoded using OneHotEncoder.
    """

    # IDENTIFY NUMERICAL FEATURES
    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # IDENTIFY CATEGORICAL FEATURES
    categorical_features = X_train.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()

    # CHECK FEATURE CATEGORIES
    if not numerical_features and not categorical_features:
        raise ValueError("No numerical or categorical features found.")

    # CREATE PREPROCESSING TRANSFORMER
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            )
        ],
        remainder="drop"
    )

    return preprocessor


def preprocess_data(preprocessor, X_train, X_val, X_test):
    """
    Fit preprocessing on training data and transform
    training, validation, and testing data.
    """

    # FIT AND TRANSFORM TRAINING DATA
    X_train_processed = preprocessor.fit_transform(X_train)

    # TRANSFORM VALIDATION DATA
    X_val_processed = preprocessor.transform(X_val)

    # TRANSFORM TEST DATA
    X_test_processed = preprocessor.transform(X_test)

    print("\nPREPROCESSING COMPLETED")
    print("=" * 35)

    print("Training data shape:", X_train_processed.shape)
    print("Validation data shape:", X_val_processed.shape)
    print("Testing data shape:", X_test_processed.shape)

    return (
        X_train_processed,
        X_val_processed,
        X_test_processed
    )
