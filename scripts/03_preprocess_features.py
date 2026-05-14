"""
=================================================================
Step 3: Preprocess Features
=================================================================
Prepare features for machine learning:
1. Separate features (X) and target (y)
2. Identify numeric vs categorical columns
3. Standardize numeric features (StandardScaler)
4. One-hot encode categorical features
5. Split into train/test sets (80/20)
6. Save preprocessed data and feature names
=================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import pickle

# Configuration
INPUT_PATH = Path(__file__).parent.parent / "data" / "health_insurance_cleaned.csv"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "preprocessed"
OUTPUT_DIR.mkdir(exist_ok=True)

# Define column types
NUMERIC_FEATURES = ["healthcare_needed", "age", "income"]
CATEGORICAL_FEATURES = ["sex", "employment_status", "geographical_zone", "education_level"]
TARGET = "health_insurance"

def load_cleaned_data(path: str) -> pd.DataFrame:
    """Load cleaned data."""
    df = pd.read_csv(path, dtype=str)  # Load as strings
    # Convert numeric columns
    for col in NUMERIC_FEATURES + [TARGET]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    print(f"Loaded cleaned data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def preprocess_features(df: pd.DataFrame) -> tuple:
    """Preprocess features manually for better control."""
    # Separate features and target
    X = df.drop(columns=[TARGET]).copy()
    y = df[TARGET].values
    
    print(f"\nFeatures: {list(X.columns)}")
    print(f"Target: {TARGET}")
    print(f"Target distribution: {np.bincount(y)}")
    
    # Split into train/test (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Standardize numeric features
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train[NUMERIC_FEATURES])
    X_test_num = scaler.transform(X_test[NUMERIC_FEATURES])
    
    # One-hot encode categorical features
    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    X_train_cat = encoder.fit_transform(X_train[CATEGORICAL_FEATURES])
    X_test_cat = encoder.transform(X_test[CATEGORICAL_FEATURES])
    
    # Combine features
    X_train_processed = np.hstack([X_train_num, X_train_cat])
    X_test_processed = np.hstack([X_test_num, X_test_cat])
    
    # Get feature names
    num_feature_names = NUMERIC_FEATURES
    cat_feature_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_feature_names = num_feature_names + cat_feature_names
    
    print(f"\nTotal features after transformation: {len(all_feature_names)}")
    print(f"Feature names: {all_feature_names}")
    
    # Save preprocessed data as numpy arrays
    np.save(OUTPUT_DIR / "X_train.npy", X_train_processed)
    np.save(OUTPUT_DIR / "X_test.npy", X_test_processed)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "y_test.npy", y_test)
    
    # Save feature names, scaler, and encoder
    with open(OUTPUT_DIR / "feature_names.pkl", "wb") as f:
        pickle.dump(all_feature_names, f)
    
    with open(OUTPUT_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    
    with open(OUTPUT_DIR / "encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    
    print(f"\nPreprocessed data saved to: {OUTPUT_DIR}")
    
    return X_train_processed, X_test_processed, y_train, y_test, all_feature_names

def main():
    print("=" * 60)
    print("STEP 3: Feature Preprocessing")
    print("=" * 60)
    
    # Load cleaned data
    df = load_cleaned_data(INPUT_PATH)
    
    # Preprocess
    X_train, X_test, y_train, y_test, feature_names = preprocess_features(df)
    
    print("\n" + "=" * 60)
    print("Preprocessing Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()