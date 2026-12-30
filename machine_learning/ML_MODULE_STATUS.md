# Machine Learning Module – Project Status

## 1. Project Overview

**Project Name:** Real-Time Phishing Detection Using Automated Email Classification Systems

**Module:** Machine Learning

**Project Type:** Supervised Machine Learning – Binary Classification

**Purpose:** To develop a machine learning pipeline that classifies emails into two categories:

- 0 – Legitimate
- 1 – Phishing

The Machine Learning module is responsible for dataset loading, validation, cleaning, feature engineering, preprocessing, feature selection, model training, model evaluation, model export and prediction.

**Selected Classification Model:** Logistic Regression

**Feature Selection Method:** Random Forest-based feature selection

**Primary Production Artifact:** `artifacts/production/best_model_pipeline.joblib`

---

## 2. Machine Learning Directory Structure

The following represents the revised modular structure of the Machine Learning module.

```text
machine_learning/
│
├── artifacts/
│   └── production/
│       ├── best_model_pipeline.joblib
│       └── model_metadata.json
│
├── tests/
│   └── test_prediction.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   ├── data_validation.py
│   │   └── data_cleaning.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── feature_engineering.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── preprocessing.py
│   │   └── feature_selection.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── model_training.py
│   │   └── model_export.py
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   └── prediction.py
│   │
│   └── pipelines/
│       ├── __init__.py
│       ├── train_pipeline.py
│       └── prediction_pipeline.py
│
└── ML_MODULE_STATUS.md
```

### Structure Update

The following separate modules were removed as part of the modular restructuring:

- `data_splitter.py`
- `model_comparison.py`
- `model_selection.py`
- `model_evaluation.py`

Their required responsibilities are handled through the consolidated workflow and the appropriate existing training and notebook operations.

The removal of separate modules does not mean that the corresponding machine learning operations have been removed.

**Important:** The production training pipeline uses the previously selected Logistic Regression model. Model experimentation and comparison are documented separately in Notebook 08.

The optional `evaluation/` directory is not part of the current ML structure. Model evaluation is performed through the training workflow, and the results are documented in the notebooks and project documentation.

---

## 3. Source Code Responsibilities

| Component | Responsibility |
|---|---|
| `data/` | Dataset loading, validation and cleaning |
| `features/` | Feature engineering |
| `preprocessing/` | Data transformation and feature selection |
| `training/` | Model training and model export |
| `inference/` | Individual email prediction |
| `pipelines/` | Orchestration of training and prediction workflows |
| `config.py` | Centralised project paths and configuration |

### Main Pipeline Files

**train_pipeline.py**

Coordinates the complete production machine learning training workflow, including:

1. Loading the original dataset.
2. Validating the dataset.
3. Cleaning the dataset.
4. Performing feature engineering.
5. Splitting the dataset into training, validation and testing sets.
6. Fitting preprocessing transformations using training data.
7. Performing feature selection.
8. Training the selected Logistic Regression model.
9. Evaluating the trained model.
10. Exporting the complete machine learning pipeline.
11. Generating model metadata.

**prediction_pipeline.py**

Coordinates prediction operations by calling the inference module and returning the classification result and probabilities.

### Important Architecture Decision

Model experimentation, candidate comparison and final model selection are performed in Notebook 08.

After selecting Logistic Regression, the production training pipeline uses that selected model directly.

The production pipeline does not need to repeat the comparison of different candidate algorithms every time it trains the final model.

Dataset splitting and model evaluation remain part of the production training workflow.

---

## 4. Dataset Information

**Dataset:** `Cyber_03.csv`

| Information | Value |
|---|---:|
| Original dataset rows | 99,087 |
| Original dataset columns | 48 |
| Original model input features | 43 |
| Target column | `label` |
| Legitimate label | 0 |
| Phishing label | 1 |

### Dataset Preparation

The original dataset is retained in the raw data directory.

The preparation workflow includes:

1. Loading the original dataset.
2. Validating the dataset.
3. Cleaning unnecessary columns and handling identified data issues.
4. Performing feature engineering.
5. Preparing the dataset for the training workflow.

The original dataset is not split during the initial data preparation stage.

### Dataset Splitting

Dataset splitting is performed within the training pipeline after data cleaning and feature engineering.

The training workflow uses stratified splitting to preserve the class distribution.

| Dataset | Number of Rows |
|---|---:|
| Training | 69,360 |
| Validation | 14,863 |
| Testing | 14,864 |
| **Total** | **99,087** |

The split is performed in memory within the training workflow.

Intermediate split datasets are not maintained as permanent outputs.

---

## 5. Machine Learning Workflow

The implemented machine learning workflow consists of the following stages:

1. Dataset loading.
2. Dataset validation.
3. Data cleaning.
4. Feature engineering.
5. Dataset preparation.
6. Training, validation and testing split within the training pipeline.
7. Data preprocessing.
8. Feature selection.
9. Training the selected Logistic Regression model.
10. Final model evaluation using held-out test data.
11. Complete model pipeline export.
12. Prediction and input validation.

### Model Experimentation and Selection

Model experimentation was performed in Notebook 08.

The following classification algorithms were compared:

- Logistic Regression.
- Random Forest Classifier.

The comparison considered:

- Classification metrics.
- Log loss.
- Training time.
- Prediction time.

**Selected Final Model:** Logistic Regression.

Logistic Regression was selected because it provided comparable predictive performance with lower reported log loss and faster execution in the recorded comparison.

The selected model is used directly in the production training pipeline.

### Preprocessing and Feature Selection

The implemented workflow uses:

| Stage | Feature Count |
|---|---:|
| Original model input | 43 |
| After preprocessing | 102 |
| After feature selection | 51 |

**Preprocessing:**

- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- ColumnTransformer to combine transformations.

**Feature Selection:**

- Random Forest Classifier.
- SelectFromModel.
- Median feature-importance threshold.

Preprocessing and feature selection are fitted using training data. The fitted transformations are applied to validation and testing data.

---

## 6. Model Training and Evaluation Results

The modular training pipeline was executed successfully after the source-module and notebook alignment work.

### Training Execution

| Operation | Status |
|---|---|
| Raw dataset loading | Passed |
| Dataset validation | Passed |
| Data cleaning | Passed |
| Feature engineering | Passed |
| Dataset splitting | Passed |
| Preprocessing | Passed |
| Feature selection | Passed |
| Logistic Regression training | Passed |
| Final model evaluation | Passed |
| Complete pipeline export | Passed |

### Selected Model

**Logistic Regression**

The final model was selected through the model experimentation and comparison performed in Notebook 08.

The production training pipeline uses the selected Logistic Regression model.

### Final Test Evaluation

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 1.0000 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1-score | 1.0000 |
| ROC-AUC | 1.0000 |
| Log Loss | 0.0004 |

### Confusion Matrix

```text
                 Predicted
                 Legitimate  Phishing

Actual Legitimate   10271       0
Actual Phishing         0    4593
```

**Important:** These are the results from the successfully executed modular training pipeline. Perfect test scores should not be treated as proof of real-world performance on emails from independent sources. Further independent-data validation is still important.

---

## 7. Model Artifacts and Metadata

The production model artifacts are organised inside the Machine Learning module.

### Production Directory

```text
machine_learning/
│
└── artifacts/
    └── production/
        ├── best_model_pipeline.joblib
        └── model_metadata.json
```

### Main Production Artifact

**File:** `best_model_pipeline.joblib`

**Status:** Successfully exported and loaded during verification.

The complete Scikit-learn pipeline contains three main steps:

1. Preprocessor.
2. Feature Selector.
3. Logistic Regression Classifier.

The complete pipeline accepts the prepared original 43 input features and internally performs preprocessing, feature selection and classification.

### Model Metadata

**File:** `model_metadata.json`

**Status:** Successfully generated during model export.

The metadata records relevant information, including:

- Selected model name.
- Pipeline components.
- Input feature count.
- Selected feature count.
- Model classes.
- Dataset information.
- Dataset split sizes.
- Feature selection information.
- Test evaluation metrics.
- Confusion matrix.
- Random state.
- Artifact filename.

The metadata is generated as part of the model export workflow.

### Artifact Management

The complete pipeline is the primary artifact required for prediction and future backend integration.

Separate preprocessing, feature-selector and classifier pickle files are not required for the current integrated prediction workflow.

Previous standalone model artifacts are subject to final review before removal. They are not required by the current integrated prediction workflow.

---

## 8. Prediction Module

**File:** `src/inference/prediction.py`

The prediction module loads the complete saved machine learning pipeline and generates predictions from prepared email features.

### Implemented Responsibilities

- Validating the input DataFrame.
- Rejecting empty inputs.
- Checking duplicate column names.
- Identifying missing and unexpected features.
- Ensuring the correct input feature order.
- Loading the complete trained model pipeline.
- Generating the email classification.
- Returning legitimate and phishing probabilities.

### Prediction Pipeline

**File:** `src/pipelines/prediction_pipeline.py`

The prediction pipeline coordinates model loading and prediction operations and displays the classification result and corresponding probabilities.

### Expected Output

- Classification.
- Prediction label.
- Phishing probability.
- Legitimate probability.

### Input Requirement

The current ML prediction module accepts prepared feature input containing the expected 43 model input features.

It does not independently retrieve a raw email from Gmail or Outlook and extract all required model features.

The future backend and email-processing components must prepare the expected model input before calling the prediction pipeline.

---

## 9. Verification and Testing Status

### Training Pipeline Verification

The following training workflow was executed successfully from the `machine_learning` directory:

```powershell
python -m src.pipelines.train_pipeline
```

**Execution result:** Successful.

The workflow completed data preparation, dataset splitting, preprocessing, feature selection, Logistic Regression training, test evaluation and production artifact export.

### Production Artifact Verification

The production artifact and metadata were checked after training.

| Verification | Result |
|---|---|
| Production model file exists | Passed |
| Metadata file exists | Passed |
| Pipeline loading | Passed |
| Preprocessor component | Verified |
| Feature selector component | Verified |
| Logistic Regression classifier | Verified |
| Expected input features | 43 |
| Selected features | 51 |

### Notebook Verification

The following notebooks were updated and executed as part of the notebook and source-code alignment work:

- `05_train_val_test_split.ipynb`
- `06_ml_preprocessing.ipynb`
- `07_feature_selection.ipynb`
- `08_model_training_testing_and_saving.ipynb`

The notebooks perform their respective splitting, preprocessing, feature selection and model experimentation operations without requiring the deleted intermediate dataset directories.

The earlier notebook development workflow and the production source workflow were compared to ensure that the feature definitions and model input requirements were aligned.

### Prediction Test

The prediction test was executed using:

```powershell
python -m pytest tests/test_prediction.py -v -s
```

**Test result:**

```text
collected 1 item

tests/test_prediction.py PASSED

==============================
1 passed
==============================
```

### Verified Prediction Test Output

The test successfully:

- Loaded the production model pipeline.
- Prepared a sample email feature record.
- Generated a classification result.
- Returned class probabilities.
- Compared the prediction with the sample's actual label.
- Passed the probability validity checks.

The verified sample result was:

| Information | Result |
|---|---|
| Actual label | 1 – Phishing |
| Predicted label | 1 – Phishing |
| Classification | Phishing |
| Phishing probability | 100% |
| Legitimate probability | 0% |
| Prediction matches actual label | True |

### Current Verification Summary

| Verification | Current Status |
|---|---|
| Modular training pipeline execution | Passed |
| Preprocessing and feature selection | Passed |
| Logistic Regression training | Passed |
| Test evaluation | Passed |
| Complete model pipeline export | Passed |
| Production model and metadata loading | Passed |
| Notebook 05 execution | Passed |
| Notebook 06 execution | Passed |
| Notebook 07 execution | Passed |
| Notebook 08 execution | Passed |
| Model loading through prediction workflow | Passed |
| Prediction pipeline test | Passed |
| Probability validation | Passed |
| Sample prediction verification | Passed |
| Source directory structure review | Passed |
| Documentation alignment | Updated; final review remains |
| Standalone artifact cleanup | Pending |

The successful prediction test verifies the current prediction workflow. Additional module-level and independent-data tests may be added as required.

---

## 10. Current Data Management

The current project maintains the following data directories:

| Directory | Contents | Current Decision |
|---|---|---|
| `data/raw/` | Original dataset and column description | Retain |
| `data/cleaned/` | Cleaned dataset | Retain |
| `data/processed/` | Feature-engineered dataset | Retain |
| `data/split/` | Intermediate train, validation and test datasets | Removed |
| `data/preprocessed/` | Intermediate transformed datasets and standalone preprocessor artifact | Removed |
| `data/selected/` | Intermediate selected-feature datasets and standalone feature selector artifact | Removed |

The revised training pipeline performs dataset splitting, preprocessing and feature selection within the workflow.

The intermediate dataset directories were removed after checking their references and updating the notebook workflow.

The notebooks no longer require these saved intermediate files.

The unified production pipeline remains available at:

`machine_learning/artifacts/production/best_model_pipeline.joblib`

The original, cleaned and feature-engineered datasets are retained for their respective stages of the project.

---

## 11. Remaining Work Before Live Application Integration

Although the core ML training and prediction workflows have been implemented, additional work is required before processing real incoming emails automatically.

The model expects 43 prepared input features. These features cannot all be obtained from raw email text alone.

The future backend must handle:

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

## 12. Current Module Status

### Implemented

- Modular ML source structure created.
- Data loading module implemented.
- Data validation module implemented.
- Data cleaning module implemented.
- Feature engineering module implemented.
- Preprocessing module implemented.
- Feature selection module implemented.
- Model training module implemented.
- Model export module implemented.
- Inference prediction module implemented.
- Training pipeline implemented.
- Prediction pipeline implemented.
- Complete production model pipeline exported.
- Model metadata generated.
- Modular training pipeline executed successfully.
- Production model and metadata verified.
- Prediction test executed successfully.

### Completed Restructuring

- Removed separate `data_splitter.py`.
- Removed separate `model_comparison.py`.
- Removed separate `model_selection.py`.
- Removed separate `model_evaluation.py`.
- Retained the necessary dataset splitting and model evaluation operations in the training workflow.
- Kept model experimentation and final model selection documented in Notebook 08.
- Integrated complete pipeline export into the training workflow.
- Removed unnecessary intermediate data directories:
  - `data/split/`
  - `data/preprocessed/`
  - `data/selected/`
- Updated the relevant notebooks to work without saved intermediate datasets.
- Compared notebook operations with source-code operations.
- Successfully executed the source training pipeline.
- Verified the production model and metadata.
- Verified the prediction workflow.
- Removed the unused `evaluation/` directory.
- Updated the ML module documentation to reflect the current structure.

### Remaining ML Cleanup and Verification

- Review obsolete standalone model artifacts before removal.
- Review and finalize project dependencies in `requirements.txt`.
- Complete the remaining project-level structure and documentation review.
- Perform final ML module verification after any required changes.

---

## 13. Next Development Stage

The immediate priority is to complete the remaining Machine Learning cleanup and project-level verification.

The next steps are:

1. Review previous standalone model artifacts.
2. Review project documentation and requirements.
3. Verify the final project-level folder structure.
4. Perform final training pipeline and prediction verification if any training-related changes are made.
5. Confirm that the Machine Learning module is ready for backend integration.

After the Machine Learning module is completed and verified, the next major development stage will be **Backend Development**.

The backend will connect incoming email data with the trained machine learning pipeline, prepare the required 43 features, generate predictions and provide classification results to the frontend.

The Machine Learning module will serve as the prediction engine for the complete phishing detection application.

---

**Document Purpose:** Records the current architecture, implementation status, training results, production artifacts, verification activities and remaining work of the Machine Learning module.

**Last Updated:** 30 December 2026.