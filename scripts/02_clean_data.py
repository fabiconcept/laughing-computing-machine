"""
=================================================================
Step 2: Clean Data
=================================================================
Cleans the raw data by:
1. Handling missing values:
   - Numeric columns: fill with median
   - Categorical columns: fill with mode
2. Standardizing categorical formatting:
   - Strip whitespace
   - Normalize case (lowercase for consistency)
   - Handle inconsistent labels
3. Handle invalid values (e.g., negative ages)
=================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Configuration
INPUT_PATH = Path(__file__).parent.parent / "data" / "health_insurance_data.csv"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "health_insurance_cleaned.csv"

def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset."""
    df = pd.read_csv(path)
    print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def standardize_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize categorical column formatting."""
    categorical_cols = ["sex", "employment_status", "geographical_zone", "education_level"]
    
    for col in categorical_cols:
        if col in df.columns:
            # Strip whitespace
            df[col] = df[col].astype(str).str.strip()
            # Replace empty/whitespace-only with NaN
            df[col] = df[col].replace(r'^\s*$', np.nan, regex=True)
            # Normalize case for consistency
            df[col] = df[col].str.title()
            
    # Fix inconsistent employment labels
    employment_map = {
        "Employed": "Employed",
        "Self-Employed": "Self-Employed",
        "Unemployed": "Unemployed",
        "Student": "Student",
        "Retired": "Retired"
    }
    df["employment_status"] = df["employment_status"].map(employment_map).fillna(df["employment_status"])
    
    # Fix inconsistent education labels
    education_map = {
        "No Education": "No Education",
        "Primary": "Primary",
        "Secondary": "Secondary",
        "Tertiary": "Tertiary",
        "Post-Graduate": "Post-Graduate"
    }
    df["education_level"] = df["education_level"].map(education_map).fillna(df["education_level"])
    
    print(f"\nStandardized categorical columns")
    return df

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values appropriately."""
    # Numeric columns: fill with median
    numeric_cols = ["age", "income", "healthcare_needed"]
    for col in numeric_cols:
        if col in df.columns and df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Filled {col} missing values with median: {median_val}")
    
    # Categorical columns: fill with mode
    categorical_cols = ["sex", "employment_status", "geographical_zone", "education_level"]
    for col in categorical_cols:
        if col in df.columns and df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"Filled {col} missing values with mode: {mode_val}")
    
    return df

def handle_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle invalid values."""
    # Age should be between 18 and 100
    df["age"] = df["age"].clip(lower=18, upper=100)
    
    # Income should be positive
    df["income"] = df["income"].clip(lower=0)
    
    print("\nHandled invalid values")
    return df

def validate_data(df: pd.DataFrame) -> None:
    """Validate cleaned data."""
    print("\n=== Data Validation ===")
    print(f"Shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"\nColumn dtypes:\n{df.dtypes}")
    print(f"\nUnique values in categorical columns:")
    for col in ["sex", "employment_status", "geographical_zone", "education_level"]:
        print(f"  {col}: {df[col].nunique()} unique values -> {df[col].unique()}")

def main():
    print("=" * 60)
    print("STEP 2: Data Cleaning")
    print("=" * 60)
    
    # Load data
    df = load_data(INPUT_PATH)
    
    # Clean data
    df = standardize_categorical(df)
    df = handle_missing_values(df)
    df = handle_invalid_values(df)
    
    # Validate
    validate_data(df)
    
    categorical_cols = ["sex", "employment_status", "geographical_zone", "education_level"]
    
    # Convert string columns to regular Python strings for sklearn compatibility
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
    
    # Save cleaned data
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nCleaned data saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()