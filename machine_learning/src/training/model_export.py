
import json
import joblib

from pathlib import Path
from datetime import datetime, timezone

from sklearn.pipeline import Pipeline

from src.config import MODEL_DIR


def export_model(
    preprocessor,
    feature_selector,
    final_model,
    additional_metadata=None
):
    """
    Combine preprocessing, feature selection, and the
    final classifier into one complete ML pipeline.

    Operations:
    - Validate pipeline components.
    - Create the complete ML pipeline.
    - Create the production artifact directory.
    - Export the pipeline as a joblib file.
    - Generate and save model metadata.

    Returns:
        Pipeline: Complete fitted phishing detection pipeline.
    """

    # 1. VALIDATE PIPELINE COMPONENTS
    components = {
        "Preprocessor": preprocessor,
        "Feature selector": feature_selector,
        "Final model": final_model
    }

    for component_name, component in components.items():

        if component is None:
            raise ValueError(
                f"{component_name} cannot be None."
            )

        if component_name != "Final model" and not hasattr(
            component, "transform"
        ):
            raise TypeError(
                f"{component_name} must support transform()."
            )

        if component_name == "Final model" and not hasattr(
            component, "predict"
        ):
            raise TypeError(
                "Final model must support predict()."
            )

    # 2. VALIDATE ADDITIONAL METADATA
    if additional_metadata is not None and not isinstance(
        additional_metadata, dict
    ):
        raise TypeError(
            "Additional metadata must be provided as a dictionary."
        )

    # 3. CREATE THE COMPLETE MODEL PIPELINE
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("selector", feature_selector),
            ("classifier", final_model)
        ]
    )

    # 4. CREATE PRODUCTION MODEL DIRECTORY
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 5. DEFINE ARTIFACT PATHS
    model_path = MODEL_DIR / "best_model_pipeline.joblib"
    metadata_path = MODEL_DIR / "model_metadata.json"

    # 6. SAVE COMPLETE MODEL PIPELINE
    joblib.dump(
        model_pipeline,
        model_path
    )

    # 7. GET MODEL FEATURE INFORMATION
    input_feature_count = int(
        preprocessor.n_features_in_
    )

    selected_feature_count = int(
        feature_selector.get_support().sum()
    )

    # 8. PREPARE MODEL METADATA
    model_metadata = {
        "model_name": type(final_model).__name__,

        "pipeline_components": [
            "Preprocessing",
            "Random Forest Feature Selection",
            "Classification"
        ],

        "input_feature_count": input_feature_count,

        "selected_feature_count": selected_feature_count,

        "classes": [
            int(class_label)
            for class_label in final_model.classes_
        ],

        "export_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "model_artifact": model_path.name,

        "pipeline_steps": [
            step_name
            for step_name, _ in model_pipeline.steps
        ],

        "additional_metadata": additional_metadata or {}
    }

    # 9. SAVE MODEL METADATA
    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as metadata_file:

        json.dump(
            model_metadata,
            metadata_file,
            indent=4
        )

    # 10. DISPLAY EXPORT SUMMARY
    print("\nMODEL PIPELINE EXPORTED SUCCESSFULLY")
    print("=" * 40)

    print("Model:", type(final_model).__name__)
    print("Input Features:", input_feature_count)
    print("Selected Features:", selected_feature_count)

    print("Model Artifact:", model_path)
    print("Model Metadata:", metadata_path)

    return model_pipeline


def load_model(model_path=None):
    """
    Load the saved complete phishing detection pipeline.

    Parameters:
        model_path: Optional path to the saved model.

    Returns:
        Pipeline: Loaded phishing detection pipeline.
    """

    # 1. USE DEFAULT MODEL LOCATION IF NOT PROVIDED
    if model_path is None:
        model_path = MODEL_DIR / "best_model_pipeline.joblib"
    else:
        model_path = Path(model_path)

    # 2. CHECK WHETHER MODEL FILE EXISTS
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model pipeline not found: {model_path}"
        )

    # 3. LOAD SAVED PIPELINE
    model_pipeline = joblib.load(model_path)

    # 4. VALIDATE LOADED OBJECT
    if not isinstance(model_pipeline, Pipeline):
        raise TypeError(
            "The loaded artifact is not a valid "
            "Scikit-learn Pipeline."
        )

    # 5. DISPLAY LOADING INFORMATION
    print("\nMODEL PIPELINE LOADED SUCCESSFULLY")
    print("Model location:", model_path)

    return model_pipeline
