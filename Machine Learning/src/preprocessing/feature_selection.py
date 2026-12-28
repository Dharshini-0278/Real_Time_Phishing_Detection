

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

from src.config import (
    SELECTED_DATA_DIR,
    MODEL_DIR,
    RANDOM_STATE
)


def select_features(
    X_train_processed,
    X_val_processed,
    X_test_processed,
    y_train,
    preprocessor
):
    """
    Select important features using a Random Forest estimator.

    The selector is fitted only on training data.
    The fitted selector is then applied to validation
    and testing data.

    Returns:
        tuple: Selected training, validation, and testing
               datasets, selected feature names, and
               the fitted feature selector.
    """

    # CREATE RANDOM FOREST ESTIMATOR
    rf_model = RandomForestClassifier(
        random_state=RANDOM_STATE
    )

    # CREATE FEATURE SELECTOR
    feature_selector = SelectFromModel(
        estimator=rf_model,
        threshold="median"
    )

    # FIT FEATURE SELECTOR ON TRAINING DATA
    X_train_selected = feature_selector.fit_transform(
        X_train_processed,
        y_train
    )

    # TRANSFORM VALIDATION DATA
    X_val_selected = feature_selector.transform(
        X_val_processed
    )

    # TRANSFORM TEST DATA
    X_test_selected = feature_selector.transform(
        X_test_processed
    )

    # GET FEATURE NAMES FROM PREPROCESSOR
    feature_names = preprocessor.get_feature_names_out()

    # IDENTIFY SELECTED FEATURE NAMES
    selected_feature_names = feature_names[
        feature_selector.get_support()
    ]

    # CREATE SELECTED DATA DIRECTORY
    SELECTED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # SAVE SELECTED TRAINING DATA
    pd.DataFrame(
        X_train_selected,
        columns=selected_feature_names
    ).to_csv(
        SELECTED_DATA_DIR / "X_train_selected.csv",
        index=False
    )

    # SAVE SELECTED VALIDATION DATA
    pd.DataFrame(
        X_val_selected,
        columns=selected_feature_names
    ).to_csv(
        SELECTED_DATA_DIR / "X_val_selected.csv",
        index=False
    )

    # SAVE SELECTED TEST DATA
    pd.DataFrame(
        X_test_selected,
        columns=selected_feature_names
    ).to_csv(
        SELECTED_DATA_DIR / "X_test_selected.csv",
        index=False
    )

    # SAVE SELECTED FEATURE NAMES
    pd.Series(
        selected_feature_names
    ).to_csv(
        SELECTED_DATA_DIR / "selected_feature_names.csv",
        index=False,
        header=["feature_name"]
    )

    # SAVE FITTED FEATURE SELECTOR
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        feature_selector,
        MODEL_DIR / "feature_selector.pkl"
    )

    # DISPLAY RESULTS
    print("Feature selection completed successfully.")
    print("Training data:", X_train_selected.shape)
    print("Validation data:", X_val_selected.shape)
    print("Testing data:", X_test_selected.shape)
    print("Selected features:", len(selected_feature_names))
    print(
        "Feature selector saved to:",
        MODEL_DIR / "feature_selector.pkl"
    )

    return (
        X_train_selected,
        X_val_selected,
        X_test_selected,
        selected_feature_names,
        feature_selector
    )
