# Real-Time Phishing Detection Using Automated Email Classification Systems

## 1. Project Overview

Phishing attacks are a common cybersecurity threat in which attackers use deceptive emails to trick users into revealing sensitive information, clicking malicious links or downloading harmful attachments.

This project focuses on developing a machine learning-based phishing email detection system that classifies emails into two categories:

- **Legitimate:** Emails identified as genuine.
- **Phishing:** Emails identified as potentially fraudulent or malicious.

The project uses email-related features and machine learning techniques to identify suspicious patterns and classify emails.

The long-term objective is to integrate the trained machine learning model into an application that supports automated email classification.

## 2. Project Objectives

- Understand and analyze phishing-related email data.
- Clean and prepare the dataset for machine learning.
- Perform exploratory data analysis.
- Engineer meaningful features from existing email attributes.
- Apply suitable preprocessing techniques.
- Identify important features using feature selection.
- Train and compare machine learning models.
- Select and evaluate the final model.
- Develop a reusable machine learning training and prediction workflow.
- Save the complete machine learning pipeline for application integration.
- Develop an application for automated email classification.

## 3. Technologies and Tools Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Development Environment | Jupyter Notebook, VS Code |
| Testing | Pytest |
| Version Control | Git and GitHub |
| Database | MySQL (planned, if required) |

## 4. Dataset Description

The project uses the dataset provided for the phishing detection task.

**Dataset:** `Cyber_03.csv`

| Description | Details |
|---|---:|
| Original records | 99,087 |
| Original columns | 48 |
| Target variable | `label` |
| Class 0 | Legitimate |
| Class 1 | Phishing |

The dataset contains email-related attributes, including sender information, subject characteristics, URL-related information and other indicators useful for phishing detection.

The original dataset is retained in its raw form. Data cleaning and feature engineering are performed to prepare the data for machine learning.

### Processed Dataset

The prepared cleaned and feature-engineered dataset contains:

- 99,087 records.
- 44 columns, including the target variable.
- 43 input features.
- 1 target variable.

**Processed dataset:** `data/processed/phishing_cleaned_feature_engineered.csv`

## 5. Project Structure

The project follows a modular architecture that separates data processing, experimentation, reusable machine learning components and future application integration.

### Project Directory Structure

```text
Real_Time_Phishing_Detection/
│
├── backend/                                  [PLANNED]
│   └── app/
│       ├── __init__.py
│       ├── main.py
│       ├── api/
│       │   └── v1/
│       │       ├── endpoints/
│       │       │   ├── prediction.py
│       │       │   ├── email.py
│       │       │   └── health.py
│       │       └── router.py
│       ├── config/
│       │   └── settings.py
│       ├── core/
│       │   ├── security.py
│       │   ├── logging.py
│       │   └── ml/
│       │       └── model_loader.py
│       ├── integrations/
│       │   └── email_providers/
│       │       ├── gmail.py
│       │       └── outlook.py
│       ├── services/
│       │   ├── email_service.py
│       │   ├── feature_extraction_service.py
│       │   ├── classification_service.py
│       │   └── notification_service.py
│       ├── schemas/
│       │   ├── email_schema.py
│       │   └── prediction_schema.py
│       └── utils/
│           └── email_parser.py
│
├── frontend/                                 [PLANNED]
│   ├── pages/
│   │   ├── dashboard/
│   │   ├── inbox/
│   │   └── email_details/
│   ├── components/
│   │   ├── dashboard/
│   │   ├── email_list/
│   │   └── prediction/
│   ├── assets/
│   │   ├── css/
│   │   ├── js/
│   │   ├── images/
│   │   └── icons/
│   └── tests/                                [PLANNED IF REQUIRED]
│
├── data/
│   ├── raw/
│   │   ├── Cyber_03.csv
│   │   └── Cyber_03_Column_Description.txt
│   ├── cleaned/
│   │   └── cleaned_data.csv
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
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── data/
│   │   │   ├── __init__.py
│   │   │   ├── data_loader.py
│   │   │   ├── data_validation.py
│   │   │   └── data_cleaning.py
│   │   ├── features/
│   │   │   ├── __init__.py
│   │   │   └── feature_engineering.py
│   │   ├── preprocessing/
│   │   │   ├── __init__.py
│   │   │   ├── preprocessing.py
│   │   │   └── feature_selection.py
│   │   ├── training/
│   │   │   ├── __init__.py
│   │   │   ├── model_training.py
│   │   │   └── model_export.py
│   │   ├── inference/
│   │   │   ├── __init__.py
│   │   │   └── prediction.py
│   │   └── pipelines/
│   │       ├── __init__.py
│   │       ├── train_pipeline.py
│   │       └── prediction_pipeline.py
│   ├── artifacts/
│   │   └── production/
│   │       ├── best_model_pipeline.joblib
│   │       └── model_metadata.json
│   ├── tests/
│   │   └── test_prediction.py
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
└── venv/                                     [LOCAL ENVIRONMENT]
```

**Note:** This represents the current modular structure and planned application architecture. Backend, frontend, automation and deployment components are future development stages. The local virtual environment is not part of the application source code.

### Folder Responsibilities

| Folder | Description |
|---|---|
| `data/raw/` | Stores the original dataset and its column descriptions. |
| `data/cleaned/` | Stores the cleaned dataset when required. |
| `data/processed/` | Stores the cleaned and feature-engineered dataset used by the ML workflow. |
| `notebook/` | Contains notebooks for data understanding, cleaning, analysis, feature engineering, preprocessing and model development. |
| `machine_learning/src/` | Contains reusable Python modules for the machine learning workflow. |
| `machine_learning/artifacts/` | Stores the exported production machine learning pipeline and metadata. |
| `machine_learning/tests/` | Contains tests for machine learning functionality. |
| `machine_learning/ML_MODULE_STATUS.md` | Documents the implementation status of the ML module. |
| `backend/` | Reserved for backend development and model integration. |
| `frontend/` | Reserved for frontend application development. |
| `automation/` | Reserved for automated email monitoring and classification. |
| `database/` | Reserved for database resources if required. |
| `deployment/` | Reserved for application deployment resources. |
| `documentation/` | Reserved for technical and user documentation. |
| `report/` | Stores final project reports, diagrams and screenshots. |
| `modular_structure/` | Contains project architecture documentation. |

Intermediate split, preprocessed and selected-feature datasets are not maintained as permanent outputs of the revised ML workflow. The training pipeline performs these operations in memory.

### 6. Machine Learning Workflow

The project follows a structured machine learning workflow.

#### Step 1: Data Understanding

- Loaded the original phishing email dataset.
- Examined dataset dimensions, data types and feature descriptions.
- Identified the target variable and class distribution.
- Checked missing values and duplicate records.

#### Step 2: Data Cleaning

- Handled missing values and unnecessary columns.
- Removed irrelevant identifiers and columns unsuitable for model training.
- Removed the discontinued Alexa rank feature.
- Removed `brand_name_in_body` following the data preparation review.
- Checked data consistency.
- Prepared the cleaned dataset for further processing.

#### Step 3: Exploratory Data Analysis

- Analyzed the distribution of legitimate and phishing emails.
- Examined feature distributions.
- Studied relationships between input features and the target variable.
- Identified patterns and potential phishing indicators.

#### Step 4: Feature Engineering

Created additional features to improve the information available to the model, including:

- `domain_age_difference`
- `total_suspicious_indicators`
- `url_to_body_length_ratio`

#### Step 5: Dataset Preparation and Splitting

The original dataset is retained intact during the initial data preparation stage.

Data loading, validation, cleaning and feature engineering are performed before the training workflow.

Dataset splitting is carried out within the main training pipeline after feature engineering.

The implemented training workflow uses stratified splitting:

| Dataset | Number of Records |
|---|---:|
| Training | 69,360 |
| Validation | 14,863 |
| Testing | 14,864 |
| **Total** | **99,087** |

The split datasets are maintained in memory rather than saved as permanent intermediate CSV files.

#### Step 6: Data Preprocessing

The implemented preprocessing workflow applies:

- Numerical feature scaling using `StandardScaler`.
- Categorical feature encoding using `OneHotEncoder`.
- Combined transformations using `ColumnTransformer`.

The fitted preprocessing transformations are learned from training data and applied to validation and test data.

#### Step 7: Feature Selection

Random Forest-based feature selection is used to identify important features.

The implementation uses:

- Random Forest Classifier.
- `SelectFromModel`.
- Median feature-importance threshold.

The recorded feature transformation stages are:

| Stage | Number of Features |
|---|---:|
| Original model input | 43 |
| After preprocessing | 102 |
| After feature selection | 51 |

#### Step 8: Model Training and Comparison

The following machine learning algorithms were compared in Notebook 08:

- Logistic Regression.
- Random Forest Classifier.

The models were compared using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Log Loss.
- Training time.
- Prediction time.

Model comparison was performed using validation data.

#### Step 9: Final Model Selection

**Selected final model: Logistic Regression**

Both candidate models achieved identical recorded classification metrics in the validation comparison.

Logistic Regression was selected because it demonstrated lower log loss and faster training and prediction times in the evaluated experiment.

Random Forest is retained as the feature selection method.

#### Step 10: Model Evaluation

The selected model was evaluated using the held-out test dataset.

Evaluation includes:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Log Loss.
- Confusion Matrix.
- Classification Report.

The production source pipeline directly trains the previously selected Logistic Regression model. Candidate model comparison and selection are documented in Notebook 08.

#### Step 11: Model Export

The complete fitted machine learning pipeline is saved at:

`machine_learning/artifacts/production/best_model_pipeline.joblib`

The unified pipeline contains:

1. Preprocessor.
2. Random Forest-based Feature Selector.
3. Logistic Regression Classifier.

Model metadata is stored separately at:

`machine_learning/artifacts/production/model_metadata.json`

The complete pipeline is the primary model artifact intended for future backend integration.

## 7. Final Model Performance

The modular training pipeline was successfully executed after the restructuring.

### Selected Model

**Logistic Regression**

The validation comparison selected Logistic Regression based on the recorded classification performance, log loss and execution-time results.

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

| Actual / Predicted | Legitimate | Phishing |
|---|---:|---:|
| Legitimate | 10,271 | 0 |
| Phishing | 0 | 4,593 |

**Important:** These results represent performance on the held-out test split from the supplied dataset. They do not establish perfect performance on independent real-world emails. Further validation using independent datasets and real-world email samples is necessary before practical deployment.

## 8. Model Prediction and Integration

The prediction functionality is implemented in:

`machine_learning/src/inference/prediction.py`

The prediction pipeline is implemented in:

`machine_learning/src/pipelines/prediction_pipeline.py`

The prediction workflow uses the complete saved model pipeline.

### Prediction Responsibilities

- Validate the input DataFrame.
- Reject empty inputs.
- Check duplicate column names.
- Identify missing and unexpected features.
- Ensure the correct input feature order.
- Load the complete trained model pipeline.
- Generate the email classification.
- Return legitimate and phishing probabilities.

### Input Requirement

The current ML prediction module accepts prepared input containing the expected 43 model input features.

The complete pipeline internally performs preprocessing, feature selection and classification.

It does not independently retrieve raw email messages from Gmail or Outlook or extract all 43 required features from raw email content.

The future backend and email-processing components must prepare the expected model input using the same feature definitions and schema used during model training.

### Prediction Verification

The prediction workflow was tested using a prepared email feature record.

The modular prediction test successfully loaded the production model, generated a classification and returned class probabilities.

The verified test sample was classified as:

| Information | Result |
|---|---|
| Actual label | 1 – Phishing |
| Predicted label | 1 – Phishing |
| Classification | Phishing |
| Phishing probability | 100% |
| Legitimate probability | 0% |
| Prediction matches actual label | True |

An individual test-dataset sample was also evaluated in the model training notebook, where the predicted classification matched its actual label.

**Current limitation:** Automatic raw email feature extraction and Gmail or Outlook inbox monitoring have not yet been implemented.

## 9. Installation and Setup

### Prerequisites

- Python.
- Git.
- Visual Studio Code or another Python development environment.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Dharshini-0278/Real_Time_Phishing_Detection.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Real_Time_Phishing_Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Open the Project

```bash
code .
```

Open the Jupyter notebooks to explore the machine learning workflow.

**Note:** The saved model pipeline was serialized using a particular Python and Scikit-learn environment. Compatible dependency versions should be used when loading the model artifact.

## 10. Running the Machine Learning Pipeline

The modular training pipeline is located inside the Machine Learning module.

From the project root, navigate to the Machine Learning directory:

```powershell
cd machine_learning
```

Activate the project's virtual environment if it is not already active:

```powershell
..\venv\Scripts\Activate.ps1
```

Run the training pipeline:

```powershell
python -m src.pipelines.train_pipeline
```

The production pipeline coordinates:

1. Dataset loading.
2. Data validation.
3. Data cleaning.
4. Feature engineering.
5. Dataset splitting.
6. Preprocessing.
7. Feature selection.
8. Training the selected Logistic Regression model.
9. Test evaluation.
10. Production pipeline export.
11. Metadata generation.

**Note:** Model experimentation and comparison between Logistic Regression and Random Forest were performed in Notebook 08. The production training pipeline uses the selected Logistic Regression model directly. Running the training pipeline retrains the selected model and exports the pipeline and metadata. It is not necessary to run it merely to use the already exported production model.

### Running the Prediction Test

From the `machine_learning/` directory:

```powershell
python -m pytest tests/test_prediction.py -v -s
```

The prediction test checks the production model loading and prediction workflow.

## 11. GitHub Repository

**Repository:** [Real-Time Phishing Detection](https://github.com/Dharshini-0278/Real_Time_Phishing_Detection)

**Development branch:** `development`

The repository contains:

- Project notebooks.
- Reusable machine learning modules.
- Production model artifacts.
- Prediction tests.
- Project architecture documentation.
- Machine learning implementation status documentation.

The `development` branch is used for ongoing project development.

## 12. Current Development Status

### Completed Work

- [x] Dataset understanding and inspection.
- [x] Data cleaning.
- [x] Exploratory data analysis.
- [x] Feature engineering.
- [x] Initial preprocessing and feature engineering experiments.
- [x] Modular machine learning source structure created.
- [x] Data loading module implemented.
- [x] Data validation module implemented.
- [x] Data cleaning module implemented.
- [x] Feature engineering module implemented.
- [x] Preprocessing module implemented.
- [x] Feature selection module implemented.
- [x] Model training module implemented.
- [x] Model export module implemented.
- [x] Inference prediction module implemented.
- [x] Training pipeline implemented.
- [x] Prediction pipeline implemented.
- [x] Dataset splitting integrated into the training pipeline.
- [x] Model comparison and final model selection completed in Notebook 08.
- [x] Model evaluation integrated into the production training workflow.
- [x] Complete production model pipeline exported.
- [x] Model metadata generated.
- [x] Modular training pipeline executed successfully.
- [x] Production model and metadata verified.
- [x] Prediction test executed successfully.
- [x] Notebooks 05–08 updated and successfully executed.
- [x] Unnecessary intermediate dataset directories removed.
- [x] Machine Learning module status documentation updated.

### Remaining ML Cleanup and Verification

- [ ] Review obsolete standalone model artifacts before removal.
- [ ] Review and finalize project dependencies in `requirements.txt`.
- [ ] Complete the remaining project-level structure and documentation review.
- [ ] Perform final ML module verification after any required changes.
- [ ] Finalize project documentation.

### Planned Application Development

- [ ] Raw email parsing and feature extraction.
- [ ] Backend development.
- [ ] Integration of the saved ML pipeline with the backend.
- [ ] Frontend development.
- [ ] Automated email classification.
- [ ] Gmail or Outlook integration.
- [ ] Application-level testing.
- [ ] Final deployment.

## 13. Future Enhancements

Potential future improvements include:

- Integrating the model with a web application.
- Developing an email input and classification interface.
- Extracting features automatically from raw email content.
- Integrating with email services for automated inbox classification.
- Testing the model on independent real-world email datasets.
- Improving robustness against new and evolving phishing techniques.
- Adding application-level logging and monitoring.
- Deploying the application for practical use.

## 14. Conclusion

This project demonstrates a machine learning-based approach to detecting phishing emails through structured data processing, feature engineering, preprocessing, feature selection and classification.

The revised Machine Learning module includes a modular source structure, a unified training pipeline and a prediction workflow.

Logistic Regression was selected as the final classification model, with Random Forest-based feature selection. The complete preprocessing, feature selection and classification stages were assembled into a unified production pipeline and successfully exported.

The current development focus is to complete the remaining ML cleanup, dependency review and final project documentation.

After completing the Machine Learning module, the next major development phase will be backend development and integration of the trained model with an application that supports automated email classification.