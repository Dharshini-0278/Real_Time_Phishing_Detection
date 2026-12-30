# Real-Time Phishing Detection

## Modular Project Architecture

**Project title:** Real-Time Phishing Detection Using Automated Email Classification Systems

**Project type:** Supervised Machine Learning – Binary Classification

**Target variable:** Email classification (Legitimate / Phishing)

**Selected classification model:** Logistic Regression

**Feature selection method:** Random Forest-based feature selection

**Primary model artifact:** `machine_learning/artifacts/production/best_model_pipeline.joblib`

**Dataset:** `Cyber_03.csv`

**Document status:** Revised modular project structure and application development blueprint.

**Purpose:** This document describes the organisation of the existing machine learning system and the planned application architecture. It defines the responsibilities of the project modules and their intended workflow.

---

# 1. Project Root Structure

The project separates dataset management, notebook experimentation, reusable machine learning code, application development and supporting resources.

**Status indicators:**

- `[EXISTS]` – Already created or implemented.
- `[PLANNED]` – Intended for future development.
- `[OPTIONAL]` – To be included only if required.

```text
Real_Time_Phishing_Detection/
│
├── backend/                                  [PLANNED]
│   └── app/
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
├── frontend/                                 [PLANNED]
│   ├── pages/
│   │   ├── dashboard/
│   │   ├── inbox/
│   │   └── email_details/
│   │
│   ├── components/
│   │   ├── dashboard/
│   │   ├── email_list/
│   │   └── prediction/
│   │
│   ├── assets/
│   │   ├── css/
│   │   ├── js/
│   │   ├── images/
│   │   └── icons/
│   │
│   └── tests/                                [PLANNED IF REQUIRED]
│
├── data/
│   ├── raw/
│   │   ├── Cyber_03.csv
│   │   └── Cyber_03_Column_Description.txt
│   │
│   ├── cleaned/
│   │   └── cleaned_data.csv
│   │
│   └── processed/
│       └── phishing_cleaned_feature_engineered.csv
│
├── notebook/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_initial_preprocessing_and_fe.ipynb
│   ├── 05_train_val_test_split.ipynb
│   ├── 06_ml_preprocessing.ipynb
│   ├── 07_feature_selection.ipynb
│   └── 08_model_training_testing_and_saving.ipynb
│
├── machine_learning/
│   │
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   │
│   │   ├── data/
│   │   │   ├── __init__.py
│   │   │   ├── data_loader.py
│   │   │   ├── data_validation.py
│   │   │   └── data_cleaning.py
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
│   ├── artifacts/
│   │   └── production/
│   │       ├── best_model_pipeline.joblib
│   │       └── model_metadata.json
│   │
│   ├── tests/
│   │   └── test_prediction.py
│   │
│   └── ML_MODULE_STATUS.md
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
├── report/
│   ├── project_report/
│   ├── diagrams/
│   └── screenshots/
│
├── modular_structure/
│   └── PROJECT_MODULAR_STRUCTURE.md
│
├── .github/                                  [PLANNED]
│   └── workflows/
│       └── python-tests.yml
│
├── .gitignore
├── README.md
├── requirements.txt
├── project_structure.txt
│
└── venv/                                     [LOCAL ENVIRONMENT]
```

**Important:** This is the revised target structure based on the current implementation and planned application architecture. Planned components do not need to be implemented immediately. Existing files should only be moved, renamed or removed after their dependencies have been updated and verified.

---

# 2. Dataset Module

**Location:** `data/`

The data module stores the original dataset and the necessary outputs from the data preparation workflow.

## 2.1 Target Dataset Structure

```text
data/
│
├── raw/
│   ├── Cyber_03.csv
│   └── Cyber_03_Column_Description.txt
│
├── cleaned/
│   └── cleaned_data.csv
│
└── processed/
    └── phishing_cleaned_feature_engineered.csv
```

## 2.2 Directory Responsibilities

| Directory/File | Responsibility |
|---|---|
| `raw/` | Stores the original dataset and its column description. |
| `cleaned/` | Stores the dataset after the required data-cleaning operations. |
| `processed/` | Stores the cleaned and feature-engineered dataset used for model preparation. |

**Target variable:**

- `0` – Legitimate
- `1` – Phishing

## 2.3 Intermediate Dataset Management

Unnecessary intermediate dataset files should not be maintained as permanent stages of the project.

The initial data preparation workflow should operate on the complete dataset without splitting it into training, validation and testing datasets at the beginning.

The workflow should perform:

1. Data loading.
2. Data validation.
3. Data cleaning.
4. Feature engineering.

The dataset should be split into training, validation and testing sets only when the model-training workflow reaches the splitting stage.

The split datasets and temporary preprocessing and feature-selection outputs should be generated when needed by the training workflow. They do not need to be maintained as unnecessary permanent dataset files.

---

# 3. Jupyter Notebook Module

**Location:** `notebook/`

Jupyter Notebooks are used for experimentation, exploratory analysis and documenting the machine learning development process.

| Notebook | Responsibility |
|---|---|
| `01_data_understanding.ipynb` | Understand dataset structure, dimensions, columns and data types. |
| `02_data_cleaning.ipynb` | Handle missing values, duplicates and data-quality issues. |
| `03_eda.ipynb` | Perform exploratory data analysis and visualise feature relationships. |
| `04_initial_preprocessing_and_fe.ipynb` | Perform initial preprocessing and feature engineering. |
| `05_train_val_test_split.ipynb` | Document the splitting process at the model-training preparation stage. |
| `06_ml_preprocessing.ipynb` | Build and apply numerical and categorical preprocessing. |
| `07_feature_selection.ipynb` | Perform feature selection and identify important input features. |
| `08_model_training_testing_and_saving.ipynb` | Train candidate models, compare results, select the final model, evaluate it and save the complete pipeline. |

The notebooks document the experimental workflow. Reusable and maintainable Python functionality is implemented separately in `machine_learning/src/`.

The notebook workflow and modular implementation should maintain consistent feature definitions, transformations and expected model inputs.

---

# 4. Machine Learning Module

**Location:** `machine_learning/`

The machine learning module contains reusable source code, training and prediction pipelines, saved model artifacts and tests.

## 4.1 Configuration Module

**File:** `src/config.py`

Stores shared configuration values, project paths, dataset locations and settings used by the machine learning modules.

## 4.2 Data Module

**Location:** `src/data/`

| File | Responsibility |
|---|---|
| `data_loader.py` | Loads the required raw dataset and provides it to the data workflow. |
| `data_validation.py` | Validates dataset structure, required columns, data types and important data conditions. |
| `data_cleaning.py` | Performs the required data-cleaning operations, including handling identified data-quality issues and removing unnecessary columns. |

The data functions should cover the actual operations performed during the notebook workflow rather than containing only basic or incomplete implementations.

A separate `data_splitter.py` module is not required. Data splitting is coordinated inside the training pipeline at the appropriate stage.

## 4.3 Feature Engineering Module

**Location:** `src/features/`

| File | Responsibility |
|---|---|
| `feature_engineering.py` | Performs all required feature-engineering operations used in the project. |

This module contains the feature-engineering workflow, including transformations and derived features previously performed in the notebooks.

The notebook and modular implementation should produce consistent feature names, values and expected model inputs.

## 4.4 Preprocessing Module

**Location:** `src/preprocessing/`

| File | Responsibility |
|---|---|
| `preprocessing.py` | Creates and applies numerical and categorical preprocessing transformations. |
| `feature_selection.py` | Performs Random Forest-based feature selection using the configured selection method. |

Preprocessing and feature selection are fitted using the training data. The fitted transformations are then applied to validation and testing data.

## 4.5 Training Module

**Location:** `src/training/`

| File | Responsibility |
|---|---|
| `model_training.py` | Trains the selected classification model using the prepared training data. |
| `model_export.py` | Combines preprocessing, feature selection and the final classifier into one complete pipeline and exports the saved model artifact. |

Model experimentation and candidate comparison are documented in Notebook 08.

The final production training pipeline uses the selected Logistic Regression classifier directly.

A separate `model_comparison.py`, `model_selection.py` or `model_evaluation.py` module is not required in the revised source structure.

## 4.6 Inference Module

**Location:** `src/inference/`

| File | Responsibility |
|---|---|
| `prediction.py` | Loads the saved complete pipeline, validates prediction input and generates classification results and probabilities. |

## 4.7 Pipeline Module

**Location:** `src/pipelines/`

| File | Responsibility |
|---|---|
| `train_pipeline.py` | Coordinates the production training workflow, including data preparation, splitting, preprocessing, feature selection, selected-model training, evaluation and export. |
| `prediction_pipeline.py` | Coordinates model loading and prediction operations for new prepared input data. |

### Training Pipeline Workflow

The production training pipeline coordinates the following operations:

1. Load the original dataset.
2. Validate the complete dataset.
3. Clean the data.
4. Perform feature engineering.
5. Split the prepared dataset into training, validation and testing sets.
6. Fit preprocessing using training data.
7. Transform validation and testing data.
8. Perform feature selection using training data.
9. Train the selected Logistic Regression classifier.
10. Evaluate the trained model using held-out test data.
11. Export the complete fitted pipeline and metadata.

### Important Distinction

The training pipeline and prediction pipeline serve different purposes.

- The training pipeline creates and exports the fitted model.
- The prediction pipeline loads the already-trained model and generates predictions.

Model experimentation, candidate comparison and final model selection are performed in Notebook 08. The production training pipeline uses the selected Logistic Regression model directly.

The training workflow should not be executed every time a new email needs classification.

---

# 5. Model Training and Selection

The project performs supervised binary classification to identify legitimate and phishing emails.

### Candidate Classification Models

- Logistic Regression.
- Random Forest Classifier.

### Selected Classification Model

**Logistic Regression**

The final classifier was selected using the existing model comparison results from Notebook 08.

The comparison process considers:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Log loss.
- Training time.
- Prediction time.

Logistic Regression was selected because it provided comparable predictive performance with lower reported log loss and faster execution in the existing comparison.

### Feature Selection Method

Random Forest-based feature selection is performed using `SelectFromModel`.

Random Forest is used for selecting relevant features. It is not the final classification model.

### Current Feature Dimensions

| Stage | Feature Count |
|---|---:|
| Original model input | 43 |
| After preprocessing | 102 |
| After feature selection | 51 |

The complete saved pipeline accepts the expected 43 prepared input features and internally performs preprocessing and feature selection before classification.

---

# 6. Model Evaluation

**Implementation location:** `machine_learning/src/pipelines/train_pipeline.py`

Model evaluation is coordinated within the main training pipeline.

Candidate model comparison and selection are documented in Notebook 08. The production training pipeline evaluates the selected Logistic Regression model on the held-out test dataset.

### Evaluation Metrics

| Metric | Responsibility |
|---|---|
| Accuracy | Measures the proportion of correctly classified emails. |
| Precision | Measures the proportion of predicted phishing emails that are actually phishing. |
| Recall | Measures the proportion of actual phishing emails correctly detected. |
| F1-score | Combines precision and recall. |
| ROC-AUC | Measures the ability to distinguish between the two classes. |
| Log loss | Measures the quality of predicted probabilities. |

### Reported Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 1.0000 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1-score | 1.0000 |
| ROC-AUC | 1.0000 |
| Log Loss | 0.0004 |

These are the recorded results from the existing successful evaluation.

Perfect test scores should not be treated as proof of real-world performance on emails from independent sources. Further independent-data validation is required before practical deployment.

---

# 7. Model Artifacts

**Location:** `machine_learning/artifacts/production/`

The production directory stores the complete fitted machine learning pipeline and its metadata.

### Production Structure

```text
machine_learning/
└── artifacts/
    └── production/
        ├── best_model_pipeline.joblib
        └── model_metadata.json
```

### Primary Model Artifact

`best_model_pipeline.joblib`

The complete pipeline contains:

1. Preprocessor – performs fitted numerical and categorical transformations.
2. Feature selector – applies fitted Random Forest-based feature selection.
3. Classifier – performs final classification using Logistic Regression.

### Model Metadata

`model_metadata.json` stores relevant model information, including:

- Selected model name.
- Expected input feature information.
- Model classes.
- Pipeline details.
- Evaluation results.
- Artifact information.

### Artifact Management

The complete pipeline is the primary artifact required for prediction.

Separate preprocessing, feature-selector and classifier pickle files are not required for the current integrated prediction workflow.

Existing standalone artifacts from earlier workflows should only be removed after confirming that the unified production pipeline is successfully exported, loaded and used by the prediction workflow.

---

# 8. Prediction Module

**Location:** `machine_learning/src/inference/prediction.py`

The prediction module loads the complete saved machine learning pipeline and generates predictions from prepared email features.

### Prediction Workflow

1. Receive prepared email feature values.
2. Validate the input DataFrame.
3. Check the required input columns.
4. Check for missing or unexpected features.
5. Check for duplicate columns and empty input.
6. Load the complete saved model pipeline.
7. Pass the input through preprocessing and feature selection.
8. Generate the classification result.
9. Return class probabilities where available.

### Expected Output

- Legitimate.
- Phishing.
- Phishing probability.
- Legitimate probability.

**Important:** The current ML prediction module accepts prepared feature input. It does not independently retrieve a raw email from Gmail or Outlook and extract all 43 model features.

The future backend and email-processing components must prepare the expected model input before calling the prediction pipeline.

---

# 9. Backend Module

**Location:** `backend/`

**Status:** Planned.

The backend will manage application logic and coordinate communication between email providers, the machine learning prediction system and the frontend.

## 9.1 API Module

**Location:** `backend/app/api/v1/endpoints/`

| File | Responsibility |
|---|---|
| `prediction.py` | Provides an endpoint for phishing classification requests. |
| `email.py` | Handles email-related API operations. |
| `health.py` | Provides application health information. |

## 9.2 Configuration Module

**Location:** `backend/app/config/`

| File | Responsibility |
|---|---|
| `settings.py` | Maintains backend application settings and configuration. |

## 9.3 Core Module

**Location:** `backend/app/core/`

| File | Responsibility |
|---|---|
| `security.py` | Handles application security-related functionality. |
| `logging.py` | Configures application logging. |
| `ml/model_loader.py` | Loads the saved machine learning pipeline for backend use. |

## 9.4 Integration Module

**Location:** `backend/app/integrations/email_providers/`

| File | Responsibility |
|---|---|
| `gmail.py` | Handles Gmail provider integration. |
| `outlook.py` | Handles Outlook provider integration. |

These integrations will require appropriate authentication, permissions and secure credential management.

## 9.5 Services Module

**Location:** `backend/app/services/`

| File | Responsibility |
|---|---|
| `email_service.py` | Coordinates email retrieval and processing. |
| `feature_extraction_service.py` | Extracts and prepares the required model input features. |
| `classification_service.py` | Communicates with the saved ML pipeline and obtains prediction results. |
| `notification_service.py` | Handles classification-related alerts and notifications. |

## 9.6 Schemas Module

**Location:** `backend/app/schemas/`

| File | Responsibility |
|---|---|
| `email_schema.py` | Defines the structure and validation rules for email data. |
| `prediction_schema.py` | Defines the structure of prediction requests and responses. |

## 9.7 Utilities Module

**Location:** `backend/app/utils/`

| File | Responsibility |
|---|---|
| `email_parser.py` | Provides reusable email parsing functionality. |

The backend will be implemented after the machine learning restructuring and integration requirements are finalised.

---

# 10. Frontend Module

**Location:** `frontend/`

**Status:** Planned.

The frontend will provide an interface for users to interact with the phishing detection application.

## 10.1 Pages

**Location:** `frontend/pages/`

| Directory | Responsibility |
|---|---|
| `dashboard/` | Displays application summaries and classification information. |
| `inbox/` | Displays retrieved email messages. |
| `email_details/` | Displays individual email information and prediction results. |

## 10.2 Components

**Location:** `frontend/components/`

| Directory | Responsibility |
|---|---|
| `dashboard/` | Contains reusable dashboard components. |
| `email_list/` | Contains components used to display email lists. |
| `prediction/` | Contains components for classification results and phishing warnings. |

## 10.3 Assets

**Location:** `frontend/assets/`

| Directory | Responsibility |
|---|---|
| `css/` | Stores stylesheet resources. |
| `js/` | Stores frontend JavaScript resources. |
| `images/` | Stores application images. |
| `icons/` | Stores application icons. |

## 10.4 Tests

**Location:** `frontend/tests/`

Reserved for frontend testing if required.

### Intended Application Features

- Display incoming emails.
- Show email classification results.
- Identify potentially suspicious messages.
- Display phishing probability.
- Provide warnings for suspicious emails.
- Allow users to inspect classification details.

The frontend will communicate with the backend through application APIs.

---

# 11. Email Automation Module

**Location:** `automation/`

**Status:** Planned.

This module is planned to support automated email retrieval and classification.

### Planned Files

| File | Responsibility |
|---|---|
| `email_monitor.py` | Monitors the configured email source for incoming messages. |
| `email_fetcher.py` | Retrieves email messages from supported providers. |
| `classification_scheduler.py` | Coordinates scheduled email classification operations. |

### Intended Workflow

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

The initial machine learning workflow does not require a database because its training and prediction processes use local files and saved model artifacts.

---

# 13. Testing Module

## 13.1 Machine Learning Tests

**Location:** `machine_learning/tests/`

### Current Implemented Test

| File | Responsibility | Status |
|---|---|---|
| `test_prediction.py` | Tests the complete saved pipeline and prediction functionality using a prepared email feature record. | Implemented and passed |

The prediction test has successfully loaded the production pipeline, generated a classification result and verified the returned probabilities.

### Additional Tests

The following tests may be introduced as required:

- Data loading and validation.
- Data cleaning.
- Feature engineering.
- Preprocessing.
- Feature selection.
- Model pipeline export and loading.
- Prediction functionality.

These additional tests should be implemented when their corresponding testing requirements are established.

## 13.2 Backend and Frontend Tests

Backend and frontend testing resources will be introduced as those application components are implemented.

The goal is to verify individual modules and the complete application workflow.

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

## 15.1 Documentation

**Location:** `documentation/`

| File | Purpose |
|---|---|
| `system_architecture.md` | Describes the complete application architecture. |
| `api_documentation.md` | Documents backend API endpoints. |
| `ml_documentation.md` | Explains the machine learning workflow. |
| `user_guide.md` | Explains how to use the application. |

## 15.2 Project Report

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

### Files and Folders Included in GitHub

- Python source code.
- Jupyter notebooks.
- Machine learning training and prediction pipelines.
- Primary saved model artifact.
- Model metadata.
- Raw dataset and its column description.
- Required cleaned and processed dataset files.
- Project documentation.
- README and requirements files.
- Backend and frontend source code as they are implemented.
- Other required project resources.

### Files Retained Locally but Excluded from GitHub

- Intermediate training, validation and testing datasets.
- Temporary preprocessed datasets.
- Temporary feature-selection outputs.
- Temporary notebook files.
- Python virtual environment.
- Python cache files and bytecode.
- Local backup copies.

### Important Git Management Rules

1. `.gitignore` prevents new untracked matching files from being added to Git.
2. Files already tracked by Git remain tracked even if they are subsequently listed in `.gitignore`.
3. Intermediate datasets should be generated when needed rather than maintained as unnecessary permanent outputs.
4. The complete model pipeline is the primary prediction artifact.
5. Previous standalone model artifacts should be retained until the new pipeline has been verified.
6. Local backups are not part of the target project architecture or normal GitHub repository.

---

# 17. Project Workflow

The project follows two major workflows.

## 17.1 Machine Learning Development Workflow

```text
Original Raw Dataset
        |
        v
   Data Loading
        |
        v
  Data Validation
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
  Model Evaluation
        |
        v
Complete Pipeline Export
        |
        v
best_model_pipeline.joblib
        |
        v
     Prediction
```

**Splitting principle:** The original complete dataset is used for initial data preparation. The split is performed only after data cleaning and feature engineering, when the training workflow reaches the splitting stage.

Model experimentation and comparison are performed separately in Notebook 08. The production source pipeline trains the selected Logistic Regression model directly.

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
| Phase 3 | Data splitting and preprocessing | Implemented and verified |
| Phase 4 | Feature selection and model training | Implemented and verified |
| Phase 5 | Model comparison, selection and evaluation | Completed and verified |
| Phase 6 | Modular machine learning restructuring | Implemented |
| Phase 7 | Complete pipeline export and prediction verification | Completed and verified |
| Phase 8 | Final ML cleanup, dependency review and documentation alignment | In progress |
| Phase 9 | Backend development and ML integration | Planned |
| Phase 10 | Email feature extraction and provider integration | Planned |
| Phase 11 | Frontend development | Planned |
| Phase 12 | Automated email monitoring and classification | Planned |
| Phase 13 | Application testing and integration | Planned |
| Phase 14 | Deployment and final documentation | Planned |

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
9. **Deployment readiness:** Application components should be organised to support future deployment.

---

# 20. Final Architecture Summary

The project follows a modular architecture that separates machine learning experimentation, reusable source code and future application development.

| Layer | Responsibility |
|---|---|
| Data layer | Stores the raw, cleaned and processed datasets. |
| Notebook layer | Maintains experimentation and machine learning development. |
| Source code layer | Organises reusable Python machine learning modules. |
| Training layer | Coordinates data preparation, splitting, preprocessing, feature selection, selected-model training and evaluation. |
| Model layer | Stores the complete saved machine learning pipeline and metadata. |
| Inference layer | Loads the saved model and generates predictions. |
| Backend layer | Provides application logic and API services. |
| Email integration layer | Supports email retrieval, parsing and feature extraction. |
| Frontend layer | Provides the user interface and classification display. |
| Automation layer | Supports automated inbox monitoring and classification. |
| Testing layer | Supports machine learning and application quality checks. |
| Deployment layer | Supports future application deployment. |

### Central Production Artifact

```text
machine_learning/
└── artifacts/
    └── production/
        ├── best_model_pipeline.joblib
        └── model_metadata.json
```

The central production artifact combines preprocessing, Random Forest-based feature selection and Logistic Regression classification into one complete pipeline.

It accepts the expected prepared input features and performs the fitted transformations internally before generating the classification result.

### Architecture Status

This document describes the existing machine learning system and the revised proposed application architecture.

It does not claim that all planned application components have already been developed.

The architecture will be updated as the backend, email integrations, frontend, automation, testing and deployment components are completed.