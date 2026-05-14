"""
=================================================================
Step 1: Generate Synthetic Dataset
=================================================================
Creates a synthetic dataset matching the required schema:
- healthcare_needed: binary (0/1) - whether person needed healthcare
- sex: categorical (Male/Female)
- age: numeric (18-80)
- employment_status: categorical (Employed/Self-Employed/Unemployed/Student/Retired)
- income: numeric (annual income in USD)
- geographical_zone: categorical (6 zones - North Central, North East, North West, South East, South South, South West)
- education_level: categorical (No Education/Primary/Secondary/Tertiary/Post-Graduate)
- health_insurance: binary (0/1) - target variable

Added intentional issues for cleaning:
- Missing values (~5%)
- Inconsistent formatting in categorical columns (e.g., "male", "Male ", "MALE")
=================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N_SAMPLES = 5000

# Define categories with intentional inconsistencies
sex_values = ["Male", "male ", "MALE", "Female", "female ", "FEMALE"]
employment_values = ["Employed", "employed ", "EMPLOYED", "Self-Employed", "self-employed", 
                     "Unemployed", "unemployed", "Student", "student ", "Retired", "retired "]
zone_values = ["North Central", "North East", "North West", "South East", "South South", "South West"]
education_values = ["No Education", "no education", "NO EDUCATION", "Primary", "primary", 
                    "Secondary", "secondary", "Tertiary", "tertiary", "Post-Graduate", "post-graduate"]

# Generate base data
data = {
    "healthcare_needed": np.random.binomial(1, 0.3, N_SAMPLES),
    "sex": np.random.choice(sex_values, N_SAMPLES),
    "age": np.random.randint(18, 81, N_SAMPLES),
    "employment_status": np.random.choice(employment_values, N_SAMPLES),
    "income": np.random.lognormal(10.5, 1.2, N_SAMPLES).astype(int),
    "geographical_zone": np.random.choice(zone_values, N_SAMPLES),
    "education_level": np.random.choice(education_values, N_SAMPLES),
}

df = pd.DataFrame(data)

# Generate target (health_insurance) with realistic relationships
# Higher income, employment, education -> more likely to have insurance
prob = (
    0.1
    + 0.3 * (df["income"] > 50000).astype(float)
    + 0.2 * df["employment_status"].str.strip().str.lower().isin(["employed", "self-employed"]).astype(float)
    + 0.15 * df["education_level"].str.strip().str.lower().isin(["tertiary", "post-graduate"]).astype(float)
    + 0.05 * (df["age"] > 40).astype(float)
)
df["health_insurance"] = (np.random.random(N_SAMPLES) < prob).astype(int)

# Add missing values (~5% for some columns)
for col in ["age", "income", "employment_status", "education_level"]:
    mask = np.random.random(N_SAMPLES) < 0.05
    df.loc[mask, col] = np.nan

# Add some whitespace-only values for categorical columns
mask = np.random.random(N_SAMPLES) < 0.03
df.loc[mask, "sex"] = "  "

# Save to CSV
output_path = Path(__file__).parent.parent / "data" / "health_insurance_data.csv"
output_path.parent.mkdir(exist_ok=True)
df.to_csv(output_path, index=False)

print(f"Generated {N_SAMPLES} samples")
print(f"Saved to: {output_path}")
print(f"\nDataset shape: {df.shape}")
print(f"\nColumn types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nTarget distribution:\n{df['health_insurance'].value_counts(normalize=True)}")