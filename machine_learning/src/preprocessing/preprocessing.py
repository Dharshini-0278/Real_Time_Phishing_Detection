
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def create_preprocessor(X_train: pd.DataFrame):
    """
    Create a preprocessing object for numerical and
    categorical features.

    Numerical features are scaled using StandardScaler.
    Categorical features are encoded using OneHotEncoder.

    The preprocessor is created using training data only.
    """

    # 1. VALIDATE INPUT DATA
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "Training data must be a pandas DataFrame."
        )

    if X_train.empty:
        raise ValueError(
            "Training data cannot be empty."
        )

    if X_train.columns.duplicated().any():
        raise ValueError(
            "Training data contains duplicate column names."
        )

    # 2. IDENTIFY NUMERICAL FEATURES
    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # 3. IDENTIFY CATEGORICAL FEATURES
    categorical_features = X_train.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()

    # 4. CHECK FOR UNSUPPORTED FEATURE TYPES
    classified_features = (
        numerical_features + categorical_features
    )

    unsupported_features = [
        column
        for column in X_train.columns
        if column not in classified_features
    ]

    if unsupported_features:
        raise TypeError(
            "Unsupported feature data types found: "
            f"{unsupported_features}"
        )

    # 5. CHECK FEATURE CATEGORIES
    if not numerical_features and not categorical_features:
        raise ValueError(
            "No numerical or categorical features found."
        )

    # 6. CREATE PREPROCESSING TRANSFORMER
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


def preprocess_data(
    preprocessor,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame
):
    """
    Fit preprocessing on training data and transform
    training, validation, and testing data.

    Validation and testing data are transformed using
    the preprocessor fitted on training data.
    """

    # 1. VALIDATE INPUT DATA
    datasets = {
        "Training": X_train,
        "Validation": X_val,
        "Testing": X_test
    }

    for dataset_name, dataset in datasets.items():

        if not isinstance(dataset, pd.DataFrame):
            raise TypeError(
                f"{dataset_name} data must be a pandas DataFrame."
            )

        if dataset.empty:
            raise ValueError(
                f"{dataset_name} data cannot be empty."
            )

        if dataset.columns.duplicated().any():
            raise ValueError(
                f"{dataset_name} data contains duplicate column names."
            )

    # 2. CHECK FEATURE COLUMNS
    if not (
        X_train.columns.equals(X_val.columns)
        and X_train.columns.equals(X_test.columns)
    ):
        raise ValueError(
            "Training, validation, and testing data "
            "must contain the same feature columns "
            "in the same order."
        )

    # 3. FIT AND TRANSFORM TRAINING DATA
    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    # 4. TRANSFORM VALIDATION DATA
    X_val_processed = preprocessor.transform(
        X_val
    )

    # 5. TRANSFORM TEST DATA
    X_test_processed = preprocessor.transform(
        X_test
    )

    # 6. DISPLAY PREPROCESSING SUMMARY
    print("\nPREPROCESSING COMPLETED")
    print("=" * 35)

    print("Original training shape:", X_train.shape)
    print("Processed training shape:", X_train_processed.shape)

    print("Original validation shape:", X_val.shape)
    print("Processed validation shape:", X_val_processed.shape)

    print("Original testing shape:", X_test.shape)
    print("Processed testing shape:", X_test_processed.shape)

    return (
        X_train_processed,
        X_val_processed,
        X_test_processed
    )
