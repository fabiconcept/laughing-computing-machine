# ML Pipeline Checklist

## Data
- [x] Raw data files exist (Stata .dta files)
- [x] Synthetic dataset with required columns (healthcare_needed, sex, age, employment_status, income, geographical_zone, education_level, health_insurance)

## Pipeline Components
- [x] 01_generate_data.py - Create synthetic dataset
- [x] 02_clean_data.py - Clean missing values, inconsistent categorical formatting
- [x] 03_preprocess_features.py - Standardize numeric, encode categorical
- [x] 04_train_model.py - Train Random Forest / Logistic Regression
- [x] 05_evaluate_model.py - Evaluate with accuracy, precision, recall, F1

## Output Files
- data/health_insurance_data.csv (raw)
- data/health_insurance_cleaned.csv (cleaned)
- data/preprocessed/ (train/test splits + preprocessor)
- models/ (trained models)
- results/ (evaluation metrics, plots)

## To Run Pipeline
```bash
cd /Users/macbook/Work Projects/ml-data-clean
source .venv/bin/activate
python3 scripts/01_generate_data.py
python3 scripts/02_clean_data.py
python3 scripts/03_preprocess_features.py
python3 scripts/04_train_model.py
python3 scripts/05_evaluate_model.py
```