# Health Insurance Prediction ML Pipeline

A complete machine learning pipeline to predict whether a person has health insurance based on demographic and socioeconomic features.

## Features

- **Data Pipeline**: Generate synthetic data, clean missing values, preprocess features
- **ML Models**: Logistic Regression, Random Forest, Gradient Boosting
- **API**: FastAPI-based REST API for real-time predictions
- **Testing**: Comprehensive test suite including .dta file processing

## Quick Start

```bash
# Activate virtual environment
cd /Users/macbook/Work Projects/ml-data-clean
source .venv/bin/activate

# Run the full ML pipeline
python3 scripts/01_generate_data.py
python3 scripts/02_clean_data.py
python3 scripts/03_preprocess_features.py
python3 scripts/04_train_model.py
python3 scripts/05_evaluate_model.py

# Start API server
python3 -m uvicorn app:app --reload --port 8000
```

## Project Structure

```
ml-data-clean/
├── app.py                 # FastAPI application
├── CHECKLIST.md           # Project checklist
├── README.md              # This file
├── pyproject.toml         # Package configuration
├── requirements.txt       # Dependencies
│
├── data/                  # Data directory
│   ├── health_insurance_data.csv
│   ├── health_insurance_cleaned.csv
│   ├── test_predict.csv
│   ├── predictions.csv
│   └── preprocessed/      # Train/test splits & preprocessors
│
├── scripts/               # ML pipeline scripts
│   ├── 01_generate_data.py
│   ├── 02_clean_data.py
│   ├── 03_preprocess_features.py
│   ├── 04_train_model.py
│   ├── 05_evaluate_model.py
│   └── 06_predict.py
│
├── models/               # Trained models
│   ├── best_model.pkl
│   ├── all_models.pkl
│   └── model_scores.pkl
│
├── results/              # Evaluation outputs
│   ├── evaluation_results.csv
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
│
├── tests/               # Test suite
│   ├── test_api.py
│   ├── test_csv_upload.py
│   └── test_dta_files.py
│
└── docs/                # Documentation
    ├── API.md           # API reference
    ├── PIPELINE.md      # Pipeline details
    └── DATA.md          # Data documentation
```

## Documentation

- **[Pipeline](docs/PIPELINE.md)** - ML pipeline steps and execution
- **[API](docs/API.md)** - FastAPI endpoints and usage
- **[Data](docs/DATA.md)** - Data formats and feature mapping

## Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 66-69% |
| ROC-AUC | 0.72 |
| F1-Score | 0.62 |
| Recall | 0.71 |

**Key Finding**: Income is the strongest predictor (57.6% importance), followed by age (7.2%) and education (5.5%).

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |
| `/predict/csv` | POST | CSV file upload |

## Testing

```bash
# Run all API tests
python3 tests/test_api.py

# Run CSV upload test
python3 tests/test_csv_upload.py

# Run .dta file test
python3 tests/test_dta_files.py
```

## Requirements

- Python 3.10+
- pandas, numpy, scikit-learn
- FastAPI, uvicorn
- matplotlib, requests