import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline

from src.config import MODEL_DIR


def export_model(preprocessor, feature_selector, final_model):
    """
    Combine the fitted preprocessing, feature selection,
    and classification stages into one pipeline and save it.
    """

    # CREATE THE COMPLETE MODEL PIPELINE
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("feature_selector", feature_selector),
            ("classifier", final_model)
        ]
    )

    # CREATE MODEL DIRECTORY
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # SAVE COMPLETE PIPELINE
    model_path = MODEL_DIR / "best_model_pipeline.joblib"

    joblib.dump(
        model_pipeline,
        model_path
    )

    print("Complete model pipeline exported successfully.")
    print("Saved location:", model_path)

    return model_pipeline


def load_model(model_path=None):
    """
    Load the saved complete model pipeline.
    """

    if model_path is None:
        model_path = MODEL_DIR / "best_model_pipeline.joblib"

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model_pipeline = joblib.load(model_path)

    print("Model pipeline loaded successfully.")

    return model_pipeline