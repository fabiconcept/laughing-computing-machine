# Data Documentation

## Project Data

### Synthetic Data

Generated via `scripts/01_generate_data.py`:
- **File**: `data/health_insurance_data.csv`
- **Records**: 5,000 samples
- **Features**: 8 columns

| Column | Type | Description |
|--------|------|-------------|
| healthcare_needed | int | 0 or 1 |
| sex | string | Male/Female |
| age | int | 18-80 |
| employment_status | string | 5 categories |
| income | int | USD |
| geographical_zone | string | 6 Nigerian zones |
| education_level | string | 5 levels |
| health_insurance | int | Target (0/1) |

### Preprocessed Data

| File | Description |
|------|-------------|
| `X_train.npy` | Training features (4000 samples, 17 features) |
| `X_test.npy` | Test features (1000 samples, 17 features) |
| `y_train.npy` | Training labels |
| `y_test.npy` | Test labels |
| `scaler.pkl` | StandardScaler for numeric features |
| `encoder.pkl` | OneHotEncoder for categorical features |

## Survey Data (.dta Files)

Located in: `/Data/`

### Available Files

| File | Records | Description |
|------|---------|-------------|
| p2r1_sect_1.dta | 21,995 | Household roster |
| p2r1_sect_1b.dta | 13,620 | Individual demographics |
| p2r1_sect_2.dta | 20,142 | Employment status |
| p2r1_sect_5.dta | 12,897 | Health/education |
| p2r2_sect_1.dta | ~5,400 | Household (Round 2) |
| p2r3_sect_1.dta | ~9,680 | Household (Round 3) |
| p2r4_sect_1.dta | ~10,200 | Household (Round 4) |
| p2r5_sect_1.dta | ~9,965 | Household (Round 5) |

### Feature Mapping

Survey data columns mapped to model features:

| Model Feature | .dta Column | Notes |
|---------------|-------------|-------|
| sex | s2q5 | "1. MALE" or "2. FEMALE" |
| geographical_zone | zone | 1-6 (zone codes) |

Other features (age, income, employment, education) are approximated from survey patterns.

## Model Training Results

### Feature Importance (Random Forest)

| Rank | Feature | Importance |
|------|---------|-------------|
| 1 | income | 57.6% |
| 2 | age | 7.2% |
| 3 | education_level_Tertiary | 5.5% |
| 4 | education_level_Post-Graduate | 4.7% |
| 5 | employment_status_Unemployed | 4.5% |

### Performance Metrics

| Metric | Default (0.5) | Optimized (0.35) |
|--------|---------------|------------------|
| Accuracy | 0.69 | 0.66 |
| Precision | 0.64 | 0.56 |
| Recall | 0.47 | 0.71 |
| F1-Score | 0.55 | 0.62 |
| ROC-AUC | 0.72 | 0.72 |

## Output Files

### Models
- `models/best_model.pkl` - Trained Gradient Boosting model
- `models/all_models.pkl` - All trained models
- `models/model_scores.pkl` - Cross-validation scores

### Results
- `results/evaluation_results_gradient_boosting.csv` - Metrics
- `results/confusion_matrix.png` - Confusion matrix plot
- `results/roc_curve.png` - ROC curve plot
- `results/feature_importance.png` - Feature importance plot