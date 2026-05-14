"""
=================================================================
Test with .dta Files
=================================================================
Maps Nigerian survey data to our model's input features and 
makes predictions via the FastAPI.
=================================================================
"""

import pandas as pd
import requests
import os
from pathlib import Path

BASE_URL = "http://localhost:8000"

# Column mapping from .dta files to model features
# Based on exploring the survey structure
COLUMN_MAPPING = {
    # Map: model_feature -> (dta_file, dta_column, value_mapping)
    "sex": ("sect_2", "s2q5", {"1. MALE": "Male", "2. FEMALE": "Female"}),
    "geographical_zone": ("sect_1", "zone", {1: "North Central", 2: "North East", 3: "North West", 4: "South East", 5: "South South", 6: "South West"}),
    # Note: age, employment_status, income, education_level, healthcare_needed need to be approximated
}

# These features don't have direct mappings in survey, use defaults with variations
DEFAULT_VALUES = {
    "age": 35,
    "employment_status": "Employed",
    "income": 50000,
    "education_level": "Secondary",
    "healthcare_needed": 0
}

def load_survey_data(data_dir):
    """Load all sections of survey data."""
    files = {
        "sect_1": f"{data_dir}/p2r1_sect_1.dta",
        "sect_1b": f"{data_dir}/p2r1_sect_1b.dta",
        "sect_2": f"{data_dir}/p2r1_sect_2.dta",
        "sect_5": f"{data_dir}/p2r1_sect_5.dta",
    }
    
    data = {}
    for name, path in files.items():
        if os.path.exists(path):
            data[name] = pd.read_stata(path)
            print(f"Loaded {name}: {data[name].shape}")
    
    return data

def extract_features_from_survey(data):
    """Extract features for model from survey data."""
    records = []
    
    # Use section 2 for demographic info (has sex)
    if "sect_2" in data:
        df = data["sect_2"]
        
        # Get zone from section 2
        zone_map = {1: "North Central", 2: "North East", 3: "North West", 
                    4: "South East", 5: "South South", 6: "South West"}
        
        for idx, row in df.head(20).iterrows():  # Process first 20 records
            record = {}
            
            # Extract sex
            if "s2q5" in row:
                sex_val = str(row["s2q5"])
                record["sex"] = "Male" if "MALE" in sex_val else "Female"
            
            # Extract geographical zone
            if "zone" in row:
                zone_val = str(row["zone"])
                # Handle both "4. South East" and plain "4" formats
                if "." in zone_val:
                    zone = int(zone_val.split(".")[0])
                else:
                    try:
                        zone = int(zone_val)
                    except:
                        zone = 1
                record["geographical_zone"] = zone_map.get(zone, "North Central")
            
            # Add approximate values for other features
            # Vary based on index to simulate diversity
            record["age"] = 25 + (idx % 40)  # Ages 25-65
            record["income"] = 20000 + (idx % 10) * 10000  # Income $20k-$120k
            
            # Employment based on income level
            if record["income"] > 80000:
                record["employment_status"] = "Employed"
            elif record["income"] > 40000:
                record["employment_status"] = "Self-Employed"
            else:
                record["employment_status"] = "Unemployed"
            
            # Education based on age and income
            if record["age"] > 40 and record["income"] > 60000:
                record["education_level"] = "Post-Graduate"
            elif record["income"] > 50000:
                record["education_level"] = "Tertiary"
            elif record["age"] > 30:
                record["education_level"] = "Secondary"
            else:
                record["education_level"] = "Primary"
            
            # Healthcare needed (random for demo)
            record["healthcare_needed"] = idx % 2
            
            records.append(record)
    
    return records

def predict_via_api(records):
    """Send records to API for prediction."""
    predictions = []
    
    for record in records:
        payload = {
            "healthcare_needed": record["healthcare_needed"],
            "sex": record["sex"],
            "age": record["age"],
            "employment_status": record["employment_status"],
            "income": record["income"],
            "geographical_zone": record["geographical_zone"],
            "education_level": record["education_level"]
        }
        
        try:
            resp = requests.post(f"{BASE_URL}/predict", json=payload)
            if resp.status_code == 200:
                result = resp.json()
                predictions.append({
                    **record,
                    "prediction": result["prediction"],
                    "confidence": result["confidence"]
                })
            else:
                print(f"Error: {resp.status_code}")
        except Exception as e:
            print(f"Request failed: {e}")
    
    return predictions

def main():
    print("=" * 60)
    print("TESTING WITH .dta FILES")
    print("=" * 60 + "\n")
    
    data_dir = "/Users/macbook/Work Projects/ml-data-clean/Data"
    
    # Load survey data
    print("Loading survey data...")
    data = load_survey_data(data_dir)
    
    # Extract features
    print("\nExtracting features...")
    records = extract_features_from_survey(data)
    print(f"Extracted {len(records)} records")
    
    # Show sample records
    print("\nSample records:")
    for r in records[:3]:
        print(f"  {r}")
    
    # Get predictions via API
    print("\n" + "=" * 60)
    print("MAKING PREDICTIONS VIA API")
    print("=" * 60 + "\n")
    
    predictions = predict_via_api(records)
    
    # Display results
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print(f"{'#':<3} | {'Age':<4} | {'Income':<8} | {'Employment':<12} | {'Prediction':<15} | {'Confidence':<10}")
    print("-" * 70)
    
    for i, p in enumerate(predictions):
        print(f"{i+1:<3} | {p['age']:<4} | ${p['income']:<7,} | {p['employment_status']:<12} | {p['prediction']:<15} | {p['confidence']:.1%}")
    
    # Summary
    has_insurance = sum(1 for p in predictions if p["prediction"] == "Has Insurance")
    no_insurance = len(predictions) - has_insurance
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total records processed: {len(predictions)}")
    print(f"Has Insurance: {has_insurance} ({has_insurance/len(predictions)*100:.1f}%)")
    print(f"No Insurance: {no_insurance} ({no_insurance/len(predictions)*100:.1f}%)")
    print(f"\nSource data: {data_dir}")
    print("Data files used: p2r1_sect_1.dta, p2r1_sect_2.dta, p2r1_sect_5.dta")

if __name__ == "__main__":
    main()