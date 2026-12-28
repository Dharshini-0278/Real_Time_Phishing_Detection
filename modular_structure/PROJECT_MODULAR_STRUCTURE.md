# Real-Time Phishing Detection

## Modular Project Architecture

**Project title:** Real-Time Phishing Detection Using Automated Email Classification Systems

**Project type:** Supervised Machine Learning – Binary Classification

**Target variable:** Email classification (Legitimate / Phishing)

**Selected classification model:** Logistic Regression

**Feature selection method:** Random Forest-based feature selection

**Primary model artifact:** `models/best_model_pipeline.joblib`

**Dataset:** `Cyber_03.csv`

**Document status:** Living project architecture and development blueprint.

**Purpose:** This document describes the current project organization, implemented machine learning workflow and planned application architecture. It is designed around the actual work completed in this project and will be updated as additional components are implemented.

---

# 1. Project Root Structure

The project architecture separates experimentation in Jupyter Notebooks from reusable Python modules and future application components.

The following structure distinguishes between existing implementation and planned development.

**Status indicators:**

- `[EXISTS]` – Already created or implemented.
- `[PLANNED]` – Intended for future development.
- `[PLANNED IF REQUIRED]` – To be implemented only if needed.

```text
Real_Time_Phishing_Detection/
│
├── app/                                      [EXISTS - currently empty]
│   └── main.py                               [PLANNED]
│
├── backend/                                  [EXISTS - application planned]
│   └── app/                                  [PLANNED]
│       ├── __init__.py
│       ├── main.py
│       │
│       ├── api/
│       │   └── v1/
│       │       ├── endpoints/
│       │       │   ├── prediction.py
│       │       │   ├── email.py
│       │       │   └── health.py
│       │       └── router.py
│       │
│       ├── config/
│       │   └── settings.py
│       │
│       ├── core/
│       │   ├── security.py
│       │   ├── logging.py
│       │   └── ml/
│       │       └── model_loader.py
│       │
│       ├── integrations/
│       │   └── email_providers/
│       │       ├── gmail.py
│       │       └── outlook.py
│       │
│       ├── services/
│       │   ├── email_service.py
│       │   ├── feature_extraction_service.py
│       │   ├── classification_service.py
│       │   └── notification_service.py
│       │
│       ├── schemas/
│       │   ├── email_schema.py
│       │   └── prediction_schema.py
│       │
│       └── utils/
│           └── email_parser.py
│
├── frontend/                                 [EXISTS - application planned]
│   ├── pages/                                [PLANNED]
│   │   ├── dashboard/
│   │   ├── inbox/
│   │   └── email_details/
│   │
│   ├── components/                           [PLANNED]
│   │   ├── dashboard/
│   │   ├── email_list/
│   │   └── prediction/
│   │
│   ├── assets/                               [PLANNED]
│   │   ├── css/
│   │   ├── js/
│   │   ├── images/
│   │   └── icons/
│   │
│   └── tests/                                [PLANNED IF REQUIRED]
│
├── data/
│   ├── raw/                                  [EXISTS]
│   │   ├── Cyber_03.csv
│   │   └── Cyber_03_Column_Description.txt
│   │
│   └── processed/                            [EXISTS]
│       └── phishing_cleaned_feature_engineered.csv
│
├── notebook/                                 [EXISTS]
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_initial_preprocessing_and_fe.ipynb
│   ├── 05_train_val_test_split.ipynb
│   ├── 06_ml_preprocessing.ipynb
│   ├── 07_feature_selection.ipynb
│   └── 08_model_training_testing_and_saving.ipynb
│
├── Machine Learning/                         [EXISTS]
│   │
│   ├── src/                                  [EXISTS]
│   │   ├── __init__.py
│   │   ├── config.py
│   │   │
│   │   ├── data/
│   │   │   ├── __init__.py
│   │   │   ├── data_loader.py
│   │   │   ├── data_validation.py
│   │   │   ├── data_cleaning.py
│   │   │   └── data_splitter.py
│   │   │
│   │   ├── features/
│   │   │   ├── __init__.py
│   │   │   └── feature_engineering.py
│   │   │
│   │   ├── preprocessing/
│   │   │   ├── __init__.py
│   │   │   ├── preprocessing.py
│   │   │   └── feature_selection.py
│   │   │
│   │   ├── training/
│   │   │   ├── __init__.py
│   │   │   ├── model_training.py
│   │   │   ├── model_comparison.py
│   │   │   ├── model_selection.py
│   │   │   ├── model_evaluation.py
│   │   │   └── model_export.py
│   │   │
│   │   ├── inference/
│   │   │   ├── __init__.py
│   │   │   └── prediction.py
│   │   │
│   │   └── pipelines/
│   │       ├── __init__.py
│   │       ├── train_pipeline.py
│   │       └── prediction_pipeline.py
│   │
│   ├── artifacts/                            [EXISTS - currently empty]
│   │   └── production/                       [PLANNED]
│   │
│   ├── evaluation/                           [EXISTS - currently empty]
│   │   ├── metrics/                          [PLANNED]
│   │   └── reports/                          [PLANNED]
│   │
│   ├── tests/                                [EXISTS - currently empty]
│   │
│   └── ML_MODULE_STATUS.md                   [EXISTS]
│
├── models/                                   [EXISTS]
│   ├── best_model_pipeline.joblib
│   ├── model_metadata.json
│   ├── preprocessor.pkl
│   ├── feature_selector.pkl
│   └── final_phishing_model.pkl
│
├── database/                                 [PLANNED IF REQUIRED]
│   ├── schema.sql
│   ├── migrations/
│   └── queries/
│
├── automation/                               [PLANNED]
│   ├── email_monitor.py
│   ├── email_fetcher.py
│   └── classification_scheduler.py
│
├── deployment/                               [PLANNED]
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── deployment_config/
│
├── documentation/                            [PLANNED]
│   ├── system_architecture.md
│   ├── api_documentation.md
│   ├── ml_documentation.md
│   └── user_guide.md
│
├── report/                                   [EXISTS - currently empty]
│   ├── project_report/
│   ├── diagrams/
│   └── screenshots/
│
├── modular_structure/                        [EXISTS]
│   └── PROJECT_MODULAR_STRUCTURE.md
│
├── .github/                                  [PLANNED]
│   └── workflows/
│       └── python-tests.yml
│
├── .gitignore                                [EXISTS]
├── README.md                                 [EXISTS]
├── requirements.txt                          [EXISTS]
├── PROJECT_STRUCTURE.txt                     [EXISTS - LOCAL REFERENCE]
│
└── venv/                                     [LOCAL ENVIRONMENT - EXCLUDED FROM GIT]
```

**Important:** This is the proposed logical structure. Keep existing folder and file names if they already work. The planned components are architectural targets and do not require immediate creation.

The root-level `data/`, `models/`, `notebook/` and `Machine Learning/` directories are intentional and will not be moved.

---

# 2. Dataset Module

**Location:** `data/`

The dataset module stores the original dataset and the final processed dataset used for machine learning.

```text
data/
│
├── raw/
│   ├── Cyber_03.csv
│   └── Cyber_03_Column_Description.txt
│
└── processed/
    └── phishing_cleaned_feature_engineered.csv
```

### Purpose

| Directory/File | Responsibility |
|---|---|
| `raw/` | Stores the original company-provided dataset. |
| `Cyber_03.csv` | Contains the original email-related dataset and features. |
| `Cyber_03_Column_Description.txt` | Provides descriptions of the dataset columns. |
| `processed/` | Stores the final cleaned and feature-engineered dataset. |
| `phishing_cleaned_feature_engineered.csv` | Contains the prepared features used for machine learning. |

**Target variable:** Email classification.

- `0` – Legitimate
- `1` – Phishing

### Intermediate Dataset Management

During notebook experimentation, additional datasets are generated:

- Cleaned datasets.
- Training, validation and testing datasets.
- Preprocessed datasets.
- Feature-selected datasets.

These files are retained locally because they are used by the Jupyter notebooks.

They are excluded from GitHub through `.gitignore` and are not considered part of the maintained repository structure.

This separation keeps the repository focused on the essential project resources while preserving the local experimentation workflow.

---

# 3. Jupyter Notebook Module

**Location:** `notebook/`

All exploratory analysis and experimental machine learning work is maintained in Jupyter Notebooks.

| Notebook | Responsibility |
|---|---|
| `01_data_understanding.ipynb` | Understand dataset structure, dimensions, columns and data types. |
| `02_data_cleaning.ipynb` | Handle missing values, duplicates and data-quality issues. |
| `03_eda.ipynb` | Perform exploratory data analysis and visualize feature relationships. |
| `04_initial_preprocessing_and_fe.ipynb` | Perform initial preprocessing and feature engineering. |
| `05_train_val_test_split.ipynb` | Split data into training, validation and testing datasets. |
| `06_ml_preprocessing.ipynb` | Build and apply numerical and categorical preprocessing. |
| `07_feature_selection.ipynb` | Perform feature selection and identify important input features. |
| `08_model_training_testing_and_saving.ipynb` | Train models, compare results, evaluate the selected model and save the final pipeline. |

**Important:** Continue using the existing notebooks. Their names and locations represent the actual completed workflow, not a suggestion to recreate or move notebooks.

The notebooks document experimentation, while reusable functionality is maintained separately in the `Machine Learning/src/` directory.

---

# 4. Machine Learning Source Code Structure

**Location:** `Machine Learning/src/`

The `src/` directory contains reusable Python code required to reproduce the project's machine learning training and prediction workflows.

Each module has a specific responsibility.

## 4.1 Configuration Module

**File:** `config.py`

Stores shared configuration values, project paths and settings required by the machine learning modules.

## 4.2 Data Module

**Location:** `src/data/`

| File | Responsibility |
|---|---|
| `data_loader.py` | Loads the raw dataset. |
| `data_validation.py` | Validates dataset structure and required data conditions. |
| `data_cleaning.py` | Performs data-cleaning operations. |
| `data_splitter.py` | Creates training, validation and testing datasets. |

## 4.3 Feature Engineering Module

**Location:** `src/features/`

| File | Responsibility |
|---|---|
| `feature_engineering.py` | Creates additional features and applies the approved feature transformations. |

## 4.4 Preprocessing Module

**Location:** `src/preprocessing/`

| File | Responsibility |
|---|---|
| `preprocessing.py` | Builds and applies numerical and categorical preprocessing transformations. |
| `feature_selection.py` | Performs feature selection using the configured Random Forest-based selection method. |

## 4.5 Training Module

**Location:** `src/training/`

| File | Responsibility |
|---|---|
| `model_training.py` | Trains candidate classification models. |
| `model_comparison.py` | Compares candidate models using evaluation metrics and execution time. |
| `model_selection.py` | Selects the final classification model based on the comparison process. |
| `model_evaluation.py` | Evaluates the selected model using validation and test data. |
| `model_export.py` | Combines preprocessing, feature selection and classification into a complete pipeline and exports it. |

## 4.6 Inference Module

**Location:** `src/inference/`

| File | Responsibility |
|---|---|
| `prediction.py` | Loads the saved pipeline, validates prediction input and generates phishing or legitimate predictions. |

## 4.7 Pipeline Module

**Location:** `src/pipelines/`

| File | Responsibility |
|---|---|
| `train_pipeline.py` | Coordinates the complete machine learning training workflow. |
| `prediction_pipeline.py` | Coordinates model loading and prediction operations. |

### Important distinction

The training pipeline and prediction pipeline are separate workflows.

- The training pipeline loads and prepares the dataset, trains and evaluates models, selects the final model and exports the complete pipeline.
- The prediction pipeline loads the already-trained pipeline and uses it to classify new input data.

The saved machine learning pipeline is not the same as the Python training or prediction pipeline. It is the serialized Scikit-learn object used during inference.

---

# 5. Model Training and Selection

The project performs supervised binary classification to identify whether an email is legitimate or phishing.

### Candidate models

The project compares classification algorithms before selecting the final classifier.

The main compared candidates include:

- Logistic Regression
- Random Forest Classifier

### Selected model

**Logistic Regression**

The final model was selected based on the model comparison results, including:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Log loss
- Training time
- Prediction time

Logistic Regression was selected because it provided comparable predictive performance with lower log loss and faster execution in the reported comparison.

Random Forest is used separately for feature selection.

### Feature selection

The project uses Random Forest-based feature selection through `SelectFromModel`.

The feature selection process reduces the preprocessed feature space before classification.

### Current feature dimensions

| Stage | Feature count |
|---|---:|
| Original model input | 43 |
| After preprocessing | 102 |
| After feature selection | 51 |

The complete saved pipeline expects 43 original input features and internally performs preprocessing and feature selection.

---

# 6. Model Evaluation Module

The final model is evaluated using the held-out test dataset.

### Evaluation metrics

| Metric | Meaning |
|---|---|
| Accuracy | Proportion of correctly classified emails. |
| Precision | Proportion of predicted phishing emails that are actually phishing. |
| Recall | Proportion of actual phishing emails correctly detected. |
| F1-score | Harmonic mean of precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between the two classes. |
| Log loss | Measures the quality of predicted probabilities. |

### Evaluation workflow

```text
Testing Features (X_test)
          |
          v
    Saved ML Pipeline
          |
          v
     Predictions
          |
          v
 Compare with y_test
          |
          v
 Accuracy
 Precision
 Recall
 F1-score
 ROC-AUC
 Log Loss
```

### Reported final test results

| Metric | Result |
|---|---:|
| Accuracy | 1.0000 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1-score | 1.0000 |
| ROC-AUC | 1.0000 |

**Important:** These are the reported results from the current evaluation. They should be presented accurately, with the dataset characteristics and evaluation methodology clearly explained. Perfect scores should not be treated as proof of real-world performance on unseen email sources.

---

# 7. Final Machine Learning Pipeline

The complete preprocessing, feature selection and classification workflow is saved as one model pipeline.

### Pipeline architecture

```text
New Prepared Email Features
          |
          v
    Input Validation
          |
          v
      Preprocessor
          |
          v
    Feature Selector
          |
          v
 Logistic Regression
          |
          v
 Classification Result
          |
          v
 Phishing / Legitimate
```

### Production model artifact

```text
models/
│
├── best_model_pipeline.joblib
└── model_metadata.json
```

### Pipeline components

The saved `best_model_pipeline.joblib` contains three sequential steps:

1. `preprocessor` – Performs the fitted numerical and categorical transformations.
2. `feature_selector` – Applies the fitted Random Forest-based feature selection.
3. `classifier` – Performs final classification using Logistic Regression.

### Model input and output

| Property | Value |
|---|---|
| Expected input features | 43 |
| Preprocessed features | 102 |
| Selected features | 51 |
| Final classifier | Logistic Regression |
| Output classes | Legitimate / Phishing |

The complete pipeline ensures that the same fitted preprocessing and feature-selection transformations used during training are applied during prediction.

### Model metadata

`model_metadata.json` stores important model information, including:

- Selected model name.
- Model classes.
- Expected input feature information.
- Pipeline details.
- Evaluation results.
- Artifact information.

### Standalone model artifacts

The root `models/` directory also contains:

- `preprocessor.pkl`
- `feature_selector.pkl`
- `final_phishing_model.pkl`

These are retained as separate artifacts from earlier workflows.

The complete `best_model_pipeline.joblib` is the primary artifact used by the current prediction workflow. The standalone artifacts are not required separately for that workflow.

---

# 8. Prediction Module

**Location:** `Machine Learning/src/inference/prediction.py`

The prediction module loads the complete saved machine learning pipeline and generates predictions from new prepared email features.

### Prediction workflow

1. Receive prepared email feature values.
2. Validate the input DataFrame.
3. Check for missing required features.
4. Check for unexpected features.
5. Check for duplicate columns and empty input.
6. Load the saved model pipeline.
7. Pass the input through the complete pipeline.
8. Generate the classification result.
9. Return class probabilities where available.

### Example prediction output

```text
PHISHING DETECTION PREDICTION
================================

Model pipeline loaded successfully.

Classification: Legitimate

Phishing probability: 0.09%
Legitimate probability: 99.91%

INTEGRATION TEST PASSED
```

The above is an example of the reported prediction integration output, not a guarantee that every new email will receive the same result.

**Important:** The current prediction module accepts prepared feature input. It does not yet independently read a raw email from Gmail or Outlook and extract all 43 model features.

The future application must implement the required email parsing and feature extraction before passing data to the saved model.

---

# 9. Backend Module

**Location:** `backend/`

The backend will manage application logic and coordinate communication between email providers, the machine learning prediction system and the frontend.

### 9.1 API Module

**Location:** `backend/app/api/v1/endpoints/`

Planned responsibilities:

| File | Responsibility |
|---|---|
| `prediction.py` | Provides an endpoint for phishing classification requests. |
| `email.py` | Handles email-related API operations. |
| `health.py` | Provides application health information. |

### 9.2 Core Module

**Location:** `backend/app/core/`

Responsible for:

- Application security.
- Logging.
- Shared application configuration.
- Machine learning model loading and integration.

### 9.3 Integration Module

**Location:** `backend/app/integrations/email_providers/`

Responsible for connecting supported email providers.

Potential integrations:

- Gmail.
- Outlook.

Email integration will require appropriate authentication, permissions and secure credential management.

### 9.4 Services Module

**Location:** `backend/app/services/`

| Service | Responsibility |
|---|---|
| `email_service.py` | Coordinates email retrieval and processing. |
| `feature_extraction_service.py` | Extracts and prepares the required model input features. |
| `classification_service.py` | Communicates with the saved ML pipeline and obtains prediction results. |
| `notification_service.py` | Handles classification-related alerts and notifications. |

### 9.5 Schemas Module

**Location:** `backend/app/schemas/`

Defines the structure and validation rules for email requests and prediction responses.

### 9.6 Utilities Module

**Location:** `backend/app/utils/`

Contains reusable helper functions, such as email parsing and content processing.

The backend is currently planned and will be implemented after the machine learning integration requirements are finalized.

---

# 10. Frontend Module

**Location:** `frontend/`

The frontend will provide an interface for users to interact with the phishing detection application.

### Planned components

| Component | Responsibility |
|---|---|
| Dashboard | Displays email classification summaries. |
| Inbox | Displays retrieved emails. |
| Email details | Displays individual email information. |
| Prediction results | Displays phishing or legitimate classification. |
| Warning interface | Highlights emails classified as phishing. |
| API services | Communicates with the backend. |

### Intended application features

- Display incoming emails.
- Show email classification results.
- Identify potentially suspicious messages.
- Display phishing probability.
- Provide warnings for suspicious emails.
- Allow users to inspect classification details.

The frontend is currently planned and will be connected to the backend after the API and prediction services are implemented.

---

# 11. Email Automation Module

**Location:** `automation/`

This module is planned to support automated email retrieval and classification.

### Planned files

| File | Responsibility |
|---|---|
| `email_monitor.py` | Monitors the configured email source for incoming messages. |
| `email_fetcher.py` | Retrieves email messages from supported providers. |
| `classification_scheduler.py` | Coordinates scheduled email classification operations. |

### Intended workflow

```text
Configured Email Account
          |
          v
     Email Monitoring
          |
          v
      Email Retrieval
          |
          v
       Email Parsing
          |
          v
    Feature Extraction
          |
          v
      ML Prediction
          |
          v
    Classification Result
          |
          v
    Application Display
```

Automation will be implemented after email provider integration and backend prediction services are available.

---

# 12. Database Module

**Location:** `database/`

**Status:** Planned if required.

A database may be introduced to maintain persistent application information.

Potential responsibilities include:

- Email classification history.
- Prediction records.
- Application user information.
- Email processing status.
- Notification records.

The database technology and schema will be decided based on actual application requirements.

The initial ML workflow does not require a database because the current training and prediction processes use local files and saved model artifacts.

---

# 13. Evaluation and Testing Module

### 13.1 Machine Learning Evaluation

**Location:** `Machine Learning/evaluation/`

Reserved for:

- Model evaluation metrics.
- Classification reports.
- Confusion matrices.
- ROC curves.
- Evaluation summaries.

The current evaluation has been performed through the notebook and modular ML workflow. The directory is reserved for future organized evaluation outputs.

### 13.2 Machine Learning Tests

**Location:** `Machine Learning/tests/`

Reserved for testing:

- Data loading and validation.
- Data cleaning.
- Feature engineering.
- Preprocessing.
- Feature selection.
- Model training.
- Prediction functionality.

### 13.3 Backend and Frontend Tests

Testing directories will be introduced as the application components are implemented.

The goal is to verify that individual modules and the complete application workflow function correctly.

---

# 14. Deployment Module

**Location:** `deployment/`

**Status:** Planned.

This module will contain deployment-related resources when the application is ready.

Potential components include:

- Docker configuration.
- Service orchestration.
- Application environment configuration.
- Deployment scripts.

Deployment technology will be selected based on the final application framework and execution requirements.

---

# 15. Documentation and Reporting Module

### 15.1 Documentation

**Location:** `documentation/`

Planned documentation:

| File | Purpose |
|---|---|
| `system_architecture.md` | Describes the complete application architecture. |
| `api_documentation.md` | Documents backend API endpoints. |
| `ml_documentation.md` | Explains the machine learning workflow. |
| `user_guide.md` | Explains how to use the application. |

### 15.2 Project Report

**Location:** `report/`

Reserved for:

- Final project report.
- Architecture diagrams.
- Workflow diagrams.
- Screenshots.
- Evaluation results.
- Implementation documentation.

---

# 16. GitHub and Local File Management

The repository will contain the essential project files required for reviewing, understanding and reproducing the project.

### Files and folders included in GitHub

- Python source code.
- Jupyter notebooks.
- Machine learning training and prediction pipelines.
- Saved model artifacts in the root `models/` directory.
- Model metadata.
- Raw dataset and its column description.
- Final processed dataset.
- Project documentation.
- README and requirements files.
- Backend and frontend source code as they are implemented.
- Other required project resources.

### Files retained locally but excluded from GitHub

- Intermediate cleaned datasets.
- Training, validation and testing CSV files.
- Intermediate preprocessed datasets.
- Intermediate selected-feature datasets.
- Generated intermediate artifacts inside ignored data directories.
- `backups/` and its contents.
- Python virtual environment.
- Python cache files and bytecode.
- Temporary notebook files.

### Important Git management rules

1. `.gitignore` prevents new untracked matching files from being added to Git.
2. Files already tracked by Git remain tracked even if they are subsequently listed in `.gitignore`.
3. Intermediate datasets are retained locally to support the existing notebooks.
4. The backup directory is retained locally and excluded from GitHub.
5. The standalone model artifacts in the root `models/` directory are retained for now.
6. The main model pipeline and model metadata are included as important project artifacts.

The purpose of this arrangement is to maintain a useful repository without unnecessarily publishing local backups, generated intermediate datasets or environment files.

---

# 17. Project Workflow

The complete project follows two major workflows.

## 17.1 Machine Learning Development Workflow

```text
Raw Dataset
     |
     v
Data Understanding
     |
     v
Exploratory Data Analysis
     |
     v
Data Cleaning
     |
     v
Feature Engineering
     |
     v
Train / Validation / Test Split
     |
     v
Data Preprocessing
     |
     v
Feature Selection
     |
     v
Model Training
     |
     v
Model Comparison
     |
     v
Model Selection
     |
     v
Model Evaluation
     |
     v
Complete ML Pipeline Export
     |
     v
best_model_pipeline.joblib
     |
     v
Prediction
```

## 17.2 Intended Application Workflow

```text
Incoming Email
      |
      v
Email Provider Integration
      |
      v
Email Retrieval
      |
      v
Email Parsing
      |
      v
Feature Extraction
      |
      v
Input Validation
      |
      v
Backend Prediction Service
      |
      v
Saved ML Pipeline
      |
      v
Classification Result
      |
      v
Backend API
      |
      v
Frontend Dashboard / Inbox
      |
      v
Display Classification
```

The machine learning workflow is implemented. The automated application workflow is a planned development target.

---

# 18. Development Phases

| Phase | Work | Status |
|---|---|---|
| Phase 1 | Data understanding, validation and cleaning | Completed |
| Phase 2 | Exploratory data analysis and feature engineering | Completed |
| Phase 3 | Data splitting and preprocessing | Completed |
| Phase 4 | Feature selection and model training | Completed |
| Phase 5 | Model comparison, selection and evaluation | Completed |
| Phase 6 | Modular machine learning implementation | Completed |
| Phase 7 | Complete pipeline export and prediction integration | Completed |
| Phase 8 | Backend development and ML integration | Planned |
| Phase 9 | Email feature extraction and provider integration | Planned |
| Phase 10 | Frontend development | Planned |
| Phase 11 | Automated email monitoring and classification | Planned |
| Phase 12 | Application testing and integration | Planned |
| Phase 13 | Deployment and final documentation | Planned |

---

# 19. Architecture Design Principles

The project follows these design principles:

1. **Modularity:** Each component has a clearly defined responsibility.
2. **Separation of concerns:** Data processing, model training, prediction, backend logic and frontend presentation remain separate.
3. **Reusability:** Machine learning functionality is maintained in reusable Python modules instead of being limited to notebook code.
4. **Maintainability:** Source files are grouped according to their responsibilities.
5. **Scalability:** The application architecture allows additional email providers and functionality to be integrated later.
6. **Security:** Email credentials, authentication tokens and sensitive application information must be protected.
7. **Consistency:** The application must follow the same input feature requirements and preprocessing logic used during model training.
8. **Testability:** Individual components and the complete application workflow should be testable.
9. **Deployment readiness:** Application components should be organized to support future deployment.

---

# 20. Final Architecture Summary

The project follows a modular machine learning architecture that separates experimentation, reusable machine learning functionality and future application development.

| Layer | Responsibility |
|---|---|
| Data layer | Stores the raw and final processed datasets. |
| Notebook layer | Maintains experimentation and machine learning development. |
| Source code layer | Organizes reusable Python machine learning modules. |
| Training layer | Coordinates training, comparison, model selection and evaluation. |
| Model layer | Stores the complete saved machine learning pipeline and metadata. |
| Inference layer | Loads the saved model and generates predictions. |
| Backend layer | Planned application logic and API services. |
| Email integration layer | Planned email retrieval, parsing and feature extraction. |
| Frontend layer | Planned user interface and classification display. |
| Automation layer | Planned automated inbox monitoring and classification. |
| Evaluation and testing layer | Supports model and application quality checks. |
| Deployment layer | Supports future application deployment. |

### Central Production Artifact

```text
models/
└── best_model_pipeline.joblib
```

The central production artifact combines preprocessing, Random Forest-based feature selection and Logistic Regression classification into one complete pipeline.

It accepts the expected 43 prepared input features and performs the remaining transformations internally before generating the classification result.

### Architecture Status

This document describes both the currently implemented machine learning system and the proposed application architecture.

It does not claim that all planned application components have already been developed.

**The architecture will be updated as the backend, email integrations, frontend, automation, testing and deployment components are implemented.**