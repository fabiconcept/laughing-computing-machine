# ML Pipeline Documentation

## Overview

The ML pipeline consists of 5 sequential steps:

```
scripts/01_generate_data.py
        ↓
scripts/02_clean_data.py
        ↓
scripts/03_preprocess_features.py
        ↓
scripts/04_train_model.py
        ↓
scripts/05_evaluate_model.py
```

## Step 1: Generate Data

**File**: `scripts/01_generate_data.py`

Generates synthetic dataset with 5000 samples and 8 features:

| Feature | Type | Description |
|---------|------|-------------|
| healthcare_needed | binary | Whether person needed healthcare (0/1) |
| sex | categorical | Male/Female |
| age | numeric | 18-80 years |
| employment_status | categorical | Employed/Self-Employed/Unemployed/Student/Retired |
| income | numeric | Annual income (USD) |
| geographical_zone | categorical | 6 Nigerian zones |
| education_level | categorical | No Education/Primary/Secondary/Tertiary/Post-Graduate |
| health_insurance | binary | Target variable (0/1) |

**Output**: `data/health_insurance_data.csv`

## Step 2: Clean Data

**File**: `scripts/02_clean_data.py`

Cleans data by:
- Handling missing values (5% in each column)
- Standardizing categorical formatting (whitespace, case)
- Mapping inconsistent labels to standard values
- Validating data ranges

**Output**: `data/health_insurance_cleaned.csv`

## Step 3: Preprocess Features

**File**: `scripts/03_preprocess_features.py`

Preprocesses features:
- Splits into train/test (80/20)
- Standardizes numeric features (StandardScaler)
- One-hot encodes categorical features
- Saves preprocessors for inference

**Output**: `data/preprocessed/` (X_train.npy, X_test.npy, scaler.pkl, encoder.pkl)

## Step 4: Train Model

**File**: `scripts/04_train_model.py`

Trains and compares:
- Logistic Regression (baseline)
- Random Forest (with class balancing)
- Gradient Boosting

Uses GridSearchCV for hyperparameter tuning.

**Output**: `models/best_model.pkl`

## Step 5: Evaluate Model

**File**: `scripts/05_evaluate_model.py`

Evaluates with:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- ROC-AUC
- Feature Importance

Threshold tuning (optimal: 0.35) to maximize F1-score.

**Output**: `results/` (plots, metrics CSV)

## Run Full Pipeline

```bash
for i in 01 02 03 04 05; do
    python3 scripts/${i}_*.py
done
```