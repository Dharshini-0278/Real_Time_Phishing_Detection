
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SPLIT_DATA_DIR, RANDOM_STATE


def split_data(df: pd.DataFrame):
    """
    Split the feature-engineered dataset into
    training, validation, and testing datasets.

    Uses stratified splitting to preserve class distribution.
    """

    X = df.drop(columns=["label"])
    y = df["label"]

    # FIRST SPLIT: 70% TRAINING, 30% TEMPORARY
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # SECOND SPLIT: 15% VALIDATION, 15% TESTING
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    # CREATE SPLIT DIRECTORY
    SPLIT_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # SAVE INPUT FEATURES
    X_train.to_csv(SPLIT_DATA_DIR / "X_train.csv", index=False)
    X_val.to_csv(SPLIT_DATA_DIR / "X_val.csv", index=False)
    X_test.to_csv(SPLIT_DATA_DIR / "X_test.csv", index=False)

    # SAVE TARGET VARIABLES
    y_train.to_csv(SPLIT_DATA_DIR / "y_train.csv", index=False)
    y_val.to_csv(SPLIT_DATA_DIR / "y_val.csv", index=False)
    y_test.to_csv(SPLIT_DATA_DIR / "y_test.csv", index=False)

    print("Data splitting completed successfully.")
    print("Training data:", X_train.shape, y_train.shape)
    print("Validation data:", X_val.shape, y_val.shape)
    print("Testing data:", X_test.shape, y_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test
