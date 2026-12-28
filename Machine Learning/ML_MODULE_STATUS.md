# Machine Learning Module – Project Status

## 1. Project Overview

**Project Name:** Real-Time Phishing Detection Using Automated Email Classification Systems

**Module:** Machine Learning

**Purpose:** To develop a machine learning pipeline that classifies emails into two categories:

- 0 – Legitimate
- 1 – Phishing

The module includes data preparation, feature engineering, preprocessing, feature selection, model training, evaluation, model export and prediction.

---

## 2. Machine Learning Directory Structure

```text
Machine Learning/
│
├── artifacts/
│
├── evaluation/
│
├── tests/
│
└── src/
    │   config.py
    │   __init__.py
    │
    ├── data/
    │   ├── data_loader.py
    │   ├── data_validation.py
    │   ├── data_cleaning.py
    │   ├── data_splitter.py
    │   └── __init__.py
    │
    ├── features/
    │   ├── feature_engineering.py
    │   └── __init__.py
    │
    ├── preprocessing/
    │   ├── preprocessing.py
    │   ├── feature_selection.py
    │   └── __init__.py
    │
    ├── training/
    │   ├── model_training.py
    │   ├── model_comparison.py
    │   ├── model_selection.py
    │   ├── model_evaluation.py
    │   ├── model_export.py
    │   └── __init__.py
    │
    ├── inference/
    │   ├── prediction.py
    │   └── __init__.py
    │
    ├── pipelines/
    │   ├── train_pipeline.py
    │   ├── prediction_pipeline.py
    │   └── __init__.py
    │
    └── __init__.py
```

---

## 3. Source Code Responsibilities

| Component | Responsibility |
|---|---|
| data | Dataset loading, validation, cleaning and splitting |
| features | Feature engineering |
| preprocessing | Feature transformation and feature selection |
| training | Model training, comparison, selection, evaluation and export |
| inference | Individual email prediction |
| pipelines | Orchestration of training and prediction workflows |
| config.py | Centralised project paths and configuration |

### Main Pipeline Files

**train_pipeline.py**

Coordinates the complete machine learning workflow, from loading the raw dataset to exporting the final trained model.

**prediction_pipeline.py**

Coordinates the prediction workflow by calling the prediction module and returning the classification result.

---

## 4. Dataset Information

**Dataset:** Cyber_03.csv

| Information | Value |
|---|---:|
| Original dataset rows | 99,087 |
| Original dataset columns | 48 |
| Original model input features | 43 |
| Target column | label |
| Legitimate label | 0 |
| Phishing label | 1 |

### Dataset Splitting

Stratified splitting was used to preserve the class distribution.

| Dataset | Number of Rows |
|---|---:|
| Training | 69,360 |
| Validation | 14,863 |
| Testing | 14,864 |
| Total | 99,087 |

---

## 5. Machine Learning Workflow

The following stages have been implemented:

1. Dataset loading and validation.
2. Data cleaning.
3. Feature engineering.
4. Training, validation and testing split.
5. Data preprocessing.
6. Feature selection.
7. Candidate model training.
8. Model comparison using validation data.
9. Best model selection.
10. Final model evaluation using unseen test data.
11. Complete model pipeline export.
12. Prediction and input validation.

### Preprocessing and Feature Selection

- Original input features: 43
- Preprocessing: Scikit-learn preprocessing pipeline.
- Feature selection: Random Forest-based SelectFromModel.
- Selected transformed features: 51.

### Candidate Models

Two classification algorithms were compared:

- Logistic Regression
- Random Forest Classifier

**Selected Final Model:** Logistic Regression.

The selection was based on the validation comparison results, including classification performance, log loss and execution time.

---

## 6. Final Model Performance

The selected Logistic Regression model was evaluated using the unseen test dataset.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 1.00 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1-score | 1.00 |
| ROC-AUC | 1.00 |

### Confusion Matrix

```text
                 Predicted
                 Legitimate  Phishing

Actual Legitimate   10271       0
Actual Phishing         0    4593
```

**Note:** These results describe performance on the supplied held-out test dataset. They do not guarantee the same performance on real-world emails.

---

## 7. Model Artifacts and Metadata

The trained model artifacts are stored in the root-level `models/` directory, outside the Machine Learning folder.

```text
Real_Time_Phishing_Detection/
│
└── models/
    ├── best_model_pipeline.joblib
    ├── model_metadata.json
    ├── feature_selector.pkl
    ├── final_phishing_model.pkl
    └── preprocessor.pkl
```

### Main Production Artifact

**best_model_pipeline.joblib**

Contains the complete Scikit-learn pipeline with three steps:

1. Preprocessor
2. Feature Selector
3. Logistic Regression Classifier

The pipeline accepts the original 43 input features and handles preprocessing, feature selection and classification together.

### Model Metadata

**model_metadata.json**

Stores information about:

- Project and model name.
- Dataset and target labels.
- Input and selected feature counts.
- Pipeline components.
- Dataset split sizes.
- Evaluation metrics.
- Confusion matrix.
- Model artifact filename.

The metadata file was successfully parsed and verified against the saved model for pipeline structure, classifier, input feature count, selected feature count and class labels.

### Additional Model Files

The individual files `feature_selector.pkl`, `final_phishing_model.pkl` and `preprocessor.pkl` are retained as separate artifacts from earlier model workflows. The combined pipeline is the primary artifact for prediction.

---

## 8. Prediction Module

The prediction functionality is implemented in:

`src/inference/prediction.py`

The prediction module:

- Validates the input DataFrame.
- Rejects empty inputs.
- Checks duplicate column names.
- Identifies missing and unexpected features.
- Ensures the correct input feature order.
- Loads the complete trained model pipeline.
- Predicts the email classification.
- Returns phishing and legitimate probabilities.

### Prediction Pipeline

`src/pipelines/prediction_pipeline.py`

The prediction pipeline calls the inference module and displays the classification and probabilities.

---

## 9. Verification and Testing Status

The following checks have been completed successfully.

| Verification | Status |
|---|---|
| Modular training pipeline execution | Passed |
| Complete model pipeline export | Passed |
| Model loading | Passed |
| Model input schema verification | Passed |
| Prediction module testing | Passed |
| Valid input testing | Passed |
| Missing feature validation | Passed |
| Unexpected feature validation | Passed |
| Empty DataFrame validation | Passed |
| Invalid input type validation | Passed |
| Prediction pipeline integration | Passed |
| Metadata JSON syntax validation | Passed |
| Model and metadata pipeline verification | Passed |
| Classifier verification | Passed |
| Selected feature count verification | Passed |
| Class label verification | Passed |

### Sample Prediction

A test sample was successfully classified:

- Classification: Legitimate
- Legitimate probability: 99.91%
- Phishing probability: 0.09%

---

## 10. Remaining Work Before Live Application Integration

Although the core ML training and prediction workflows are implemented, additional work is required before processing real incoming emails automatically.

The model expects 43 prepared input features. These features cannot all be obtained from raw email text alone.

The backend must eventually handle:

- Raw email parsing and feature extraction.
- Sender and domain analysis.
- SPF, DKIM and DMARC information.
- URL and domain analysis.
- Redirect and landing-page inspection.
- Extraction and preparation of all required model input features.
- Integration with the saved model pipeline.
- Prediction result handling.

The extracted features must follow the same schema and definitions used during model training.

---

## 11. Current Module Status

**Implemented:**
- Modular ML source code.
- Data preparation and feature engineering.
- Preprocessing and feature selection.
- Model training and comparison.
- Final model selection and evaluation.
- Complete model pipeline export.
- Prediction and input validation.
- Model metadata creation and verification.

**Reserved for future development:**
- Automated test suite in `tests/`.
- Additional evaluation reports in `evaluation/`.
- Additional artifact organisation in `artifacts/`.

---

## 12. Next Development Stage

The next major development stage is **Backend Development**.

The backend will connect incoming email data with the trained machine learning pipeline, prepare the required 43 features, generate predictions and provide classification results to the frontend.

The Machine Learning module will serve as the prediction engine for the complete phishing detection application.

---

**Document Purpose:** Records the implementation status, architecture, artifacts, verification results and remaining integration requirements of the Machine Learning module.

