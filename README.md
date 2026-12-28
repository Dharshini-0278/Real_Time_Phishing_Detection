# Real-Time Phishing Detection Using Automated Email Classification Systems

## 1. Project Overview

Phishing attacks are a common cybersecurity threat in which attackers use deceptive emails to trick users into revealing sensitive information, clicking malicious links, or downloading harmful attachments.

This project focuses on developing a machine learning-based phishing email detection system that classifies emails into two categories:

- **Legitimate:** Emails identified as genuine.
- **Phishing:** Emails identified as potentially fraudulent or malicious.

The project uses email-related features and machine learning techniques to identify suspicious patterns and classify emails.

The long-term objective is to integrate the trained machine learning model into an application that can support automated email classification.

## 2. Project Objectives

- Understand and analyze phishing-related email data.
- Clean and prepare the dataset for machine learning.
- Perform exploratory data analysis.
- Engineer meaningful features from existing email attributes.
- Apply suitable preprocessing techniques.
- Identify important features using feature selection.
- Train and compare machine learning models.
- Select and evaluate the final model.
- Save the complete machine learning pipeline for future application integration.
- Develop an application for automated email classification as a future project phase.

## 3. Technologies and Tools Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib, Pickle |
| Development Environment | Jupyter Notebook, VS Code |
| Database | MySQL (available for future integration if required) |
| Version Control | Git and GitHub |

## 4. Dataset Description

The project uses the dataset provided for the phishing detection task.

**Dataset:** `Cyber_03.csv`

| Description | Details |
|---|---|
| Original records | 99,087 |
| Original columns | 48 |
| Target variable | Label |
| Class 0 | Legitimate |
| Class 1 | Phishing |

The dataset contains email-related attributes, including sender information, subject characteristics, URL-related information, and other indicators useful for phishing detection.

The original dataset was examined, cleaned, and transformed before model development.

### Processed Dataset

The final cleaned and feature-engineered dataset contains:

- 99,087 records.
- 44 columns, including the target variable.
- 43 input features.
- 1 target variable.

## 5. Project Structure

The project follows a modular architecture that separates data processing, experimentation, reusable machine learning components, and future application integration.

### Current Project Structure

```text
Real_Time_Phishing_Detection/
│
├── data/
│   ├── raw/
│   │   ├── Cyber_03.csv
│   │   └── Cyber_03_Column_Description.txt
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
├── Machine Learning/
│   ├── src/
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
│   │   ├── inference/
│   │   │   ├── __init__.py
│   │   │   └── prediction.py
│   │   │
│   │   ├── pipelines/
│   │   │   ├── __init__.py
│   │   │   ├── prediction_pipeline.py
│   │   │   └── train_pipeline.py
│   │   │
│   │   ├── preprocessing/
│   │   │   ├── __init__.py
│   │   │   ├── feature_selection.py
│   │   │   └── preprocessing.py
│   │   │
│   │   └── training/
│   │       ├── __init__.py
│   │       ├── model_comparison.py
│   │       ├── model_evaluation.py
│   │       ├── model_export.py
│   │       ├── model_selection.py
│   │       └── model_training.py
│   │
│   ├── artifacts/                 # Currently empty
│   ├── evaluation/                # Currently empty
│   ├── tests/                     # Currently empty
│   └── ML_MODULE_STATUS.md
│
├── models/
│   ├── best_model_pipeline.joblib
│   ├── model_metadata.json
│   ├── preprocessor.pkl
│   ├── feature_selector.pkl
│   └── final_phishing_model.pkl
│
├── modular_structure/
│   └── PROJECT_MODULAR_STRUCTURE.md
│
├── backend/       # Exists - implementation planned
├── frontend/      # Exists - implementation planned
├── report/        # Exists - currently empty
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Folder Responsibilities

| Folder | Description |
|---|---|
| `data/raw/` | Stores the original dataset and its column descriptions. |
| `data/processed/` | Stores the cleaned and feature-engineered dataset. |
| `notebook/` | Contains notebooks for data understanding, cleaning, analysis, feature engineering, preprocessing, and model development. |
| `Machine Learning/src/` | Contains reusable Python modules for the machine learning workflow. |
| `Machine Learning/artifacts/` | Reserved for future ML artifacts. |
| `Machine Learning/evaluation/` | Reserved for future evaluation outputs. |
| `Machine Learning/tests/` | Reserved for future automated tests. |
| `models/` | Stores the saved model pipeline, metadata, and supporting model artifacts. |
| `modular_structure/` | Contains project architecture documentation. |
### Folder Responsibilities

| Folder | Description |
|---|---|
| `data/raw/` | Stores the original dataset and its column descriptions. |
| `data/processed/` | Stores the cleaned and feature-engineered dataset. |
| `notebook/` | Contains notebooks for data understanding, cleaning, analysis, feature engineering, preprocessing, and model development. |
| `Machine Learning/src/` | Contains reusable Python modules for the machine learning workflow. |
| `Machine Learning/artifacts/` | Reserved for future ML artifacts. |
| `Machine Learning/evaluation/` | Reserved for future evaluation outputs. |
| `Machine Learning/tests/` | Reserved for future automated tests. |
| `models/` | Stores the saved model pipeline, metadata, and supporting model artifacts. |
| `modular_structure/` | Contains project architecture documentation. |
| `backend/` | Reserved for backend application development and model integration. |
| `frontend/` | Reserved for frontend application development. |
| `report/` | Reserved for final project documentation. |
| `report/` | Reserved for final project documentation. |

**Note:** Intermediate datasets, generated files, backups, and the virtual environment are maintained locally where needed and excluded from version control. Empty folders may not appear in GitHub until files are added.

## 6. Machine Learning Workflow

The project follows a structured machine learning workflow.

### Step 1: Data Understanding

- Loaded the original phishing email dataset.
- Examined dataset dimensions, data types, and feature descriptions.
- Identified the target variable and class distribution.
- Checked missing values and duplicate records.

### Step 2: Data Cleaning

- Handled missing values and unnecessary columns.
- Removed irrelevant identifiers and columns unsuitable for model training.
- Checked data consistency.
- Prepared the cleaned dataset for further processing.

### Step 3: Exploratory Data Analysis

- Analyzed the distribution of legitimate and phishing emails.
- Examined feature distributions.
- Studied relationships between input features and the target variable.
- Identified patterns and potential phishing indicators.

### Step 4: Feature Engineering

Created additional features to improve the information available to the model, including:

- `domain_age_difference`
- `total_suspicious_indicators`
- `url_to_body_length_ratio`

### Step 5: Data Splitting

The dataset was divided using stratified splitting:

| Dataset | Records |
|---|---:|
| Training | 69,360 |
| Validation | 14,863 |
| Testing | 14,864 |
| **Total** | **99,087** |

The split maintains the class distribution across the three datasets.

### Step 6: Data Preprocessing

Applied the following preprocessing techniques:

- Numerical feature scaling.
- Categorical feature encoding.
- One-hot encoding for categorical variables.
- Combined preprocessing through a reusable preprocessing pipeline.

### Step 7: Feature Selection

Random Forest-based feature selection was used to identify important features.

The feature transformation stages were:

| Stage | Number of Features |
|---|---:|
| Original model input | 43 |
| After preprocessing | 102 |
| After feature selection | 51 |

### Step 8: Model Training and Comparison

The following machine learning algorithms were evaluated:

- Logistic Regression
- Random Forest Classifier

The models were compared using classification performance metrics, training time, prediction time, and log loss.

### Step 9: Final Model Selection

**Selected model: Logistic Regression**

Logistic Regression was selected based on the comparison results, including its lower log loss and faster training and prediction times in the evaluated experiment.

Random Forest was retained as the feature selection method.

### Step 10: Model Evaluation

The final pipeline was evaluated using the unseen test dataset.

Evaluation metrics included:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Log Loss

### Step 11: Model Export

The complete machine learning pipeline was saved as:

`models/best_model_pipeline.joblib`

The pipeline includes:

1. Data preprocessing.
2. Random Forest-based feature selection.
3. Logistic Regression classification.

The model metadata is stored separately in:

`models/model_metadata.json`

This saved pipeline is intended for future backend integration.

## 7. Model Performance

The final Logistic Regression model achieved the following results on the held-out test dataset:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 1.0000 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1-score | 1.0000 |
| ROC-AUC | 1.0000 |

### Confusion Matrix

| Actual / Predicted | Legitimate | Phishing |
|---|---:|---:|
| Legitimate | 10,271 | 0 |
| Phishing | 0 | 4,593 |

The model correctly classified all records in the evaluated test dataset.

**Important:** These results describe performance on the supplied dataset's held-out test split. They do not establish perfect performance on real-world emails. Further validation using independent datasets and real-world email samples is necessary before practical deployment.

## 8. Model Prediction and Integration

The saved pipeline has been tested with an individual email feature sample.

The prediction pipeline accepts a DataFrame containing the expected 43 input features and performs preprocessing, feature selection, and classification internally.

An integration test using a prepared test sample successfully returned:

```text
PHISHING DETECTION PREDICTION
===================================
Model pipeline loaded successfully.
Classification: Legitimate
Phishing probability: 0.09%
Legitimate probability: 99.91%

INTEGRATION TEST PASSED
Returned classification: Legitimate
```

Input validation has also been tested for cases such as:

- Incorrect input type.
- Empty DataFrame.
- Missing features.
- Unexpected features.
- Duplicate column names.

**Current limitation:** Direct extraction of features from raw email messages and automatic Gmail or Outlook inbox monitoring have not yet been implemented.

## 9. Installation and Setup

### Prerequisites

- Python
- Git
- Visual Studio Code or another Python development environment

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

**Note:** The saved model pipeline was created using a particular Python and Scikit-learn environment. Use compatible dependency versions when loading the serialized model.

## 10. GitHub Repository

**Repository:** [Real-Time Phishing Detection](https://github.com/Dharshini-0278/Real_Time_Phishing_Detection)

**Development branch:** `development`

The repository contains the project notebooks, reusable machine learning modules, model artifacts, and architecture documentation.

## 11. Current Development Status

### Completed

- [x] Dataset understanding and inspection.
- [x] Data cleaning.
- [x] Exploratory data analysis.
- [x] Feature engineering.
- [x] Training, validation, and testing split.
- [x] Data preprocessing.
- [x] Feature selection.
- [x] Model training and comparison.
- [x] Final model selection.
- [x] Model evaluation.
- [x] Model pipeline export.
- [x] Model metadata file creation.
- [x] Modular machine learning source structure.
- [x] Individual prediction pipeline integration test.
- [x] GitHub repository setup and development branch.

### Planned

- [ ] Raw email feature extraction.
- [ ] Backend development.
- [ ] Frontend development.
- [ ] Automated email classification.
- [ ] Gmail or Outlook integration.
- [ ] Application-level testing.
- [ ] Final deployment and documentation.

## 12. Future Enhancements

Potential future improvements include:

- Integrating the model with a web application.
- Developing an email input and classification interface.
- Extracting features automatically from raw email content.
- Integrating with email services for automated inbox classification.
- Testing the model on independent real-world email datasets.
- Improving robustness against new and evolving phishing techniques.
- Deploying the application for practical use.

## 13. Conclusion

This project demonstrates a machine learning-based approach to detecting phishing emails through structured data processing, feature engineering, preprocessing, feature selection, and classification.

A complete machine learning pipeline using Random Forest-based feature selection and Logistic Regression classification has been developed, evaluated, and saved for future integration.

The next development phase focuses on connecting the trained model to an application that can support automated email classification.