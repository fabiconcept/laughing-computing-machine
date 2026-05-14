"""
=================================================================
Step 6: Inference / Prediction
=================================================================
Load trained model and make predictions on new data.

Usage:
    # Batch prediction from CSV
    python3 scripts/06_predict.py --input new_data.csv --output predictions.csv
    
    # Single person prediction
    python3 scripts/06_predict.py --person "1,Male,35,Employed,50000,North West,Tertiary"
    
    # Interactive mode
    python3 scripts/06_predict.py --interactive
=================================================================
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import sys

# Configuration
MODEL_DIR = Path(__file__).parent.parent / "models"
DATA_DIR = Path(__file__).parent.parent / "data" / "preprocessed"
RESULTS_DIR = Path(__file__).parent.parent / "results"

# Column definitions
NUMERIC_FEATURES = ["healthcare_needed", "age", "income"]
CATEGORICAL_FEATURES = ["sex", "employment_status", "geographical_zone", "education_level"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Optimal threshold from training
OPTIMAL_THRESHOLD = 0.35


def load_model_and_preprocessors():
    """Load trained model and preprocessing components."""
    with open(MODEL_DIR / "best_model.pkl", "rb") as f:
        model = pickle.load(f)
    
    with open(DATA_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    with open(DATA_DIR / "encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    
    with open(DATA_DIR / "feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    
    print("✓ Loaded model and preprocessors")
    return model, scaler, encoder, feature_names


def parse_person_string(person_str: str) -> dict:
    """Parse comma-separated person data into dict."""
    values = [v.strip() for v in person_str.split(",")]
    
    if len(values) != 7:
        raise ValueError(f"Expected 7 values, got {len(values)}")
    
    return {
        "healthcare_needed": int(values[0]),
        "sex": values[1],
        "age": int(values[2]),
        "employment_status": values[3],
        "income": int(values[4]),
        "geographical_zone": values[5],
        "education_level": values[6]
    }


def preprocess_data(df: pd.DataFrame, scaler, encoder) -> np.ndarray:
    """Apply same preprocessing as training."""
    X = df.copy()
    
    # Ensure numeric columns are float
    for col in NUMERIC_FEATURES:
        X[col] = X[col].astype(float)
    
    # Ensure categorical columns are strings
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str)
    
    # Scale numeric features
    X_num = scaler.transform(X[NUMERIC_FEATURES])
    
    # Encode categorical features
    X_cat = encoder.transform(X[CATEGORICAL_FEATURES])
    
    # Combine
    X_transformed = np.hstack([X_num, X_cat])
    
    return X_transformed


def predict(model, X, threshold=0.35):
    """Make predictions with probability scores."""
    proba = model.predict_proba(X)[:, 1]
    predictions = (proba >= threshold).astype(int)
    
    return predictions, proba


def format_output(predictions, probabilities, threshold=0.35):
    """Format predictions for display."""
    results = []
    for pred, prob in zip(predictions, probabilities):
        result = {
            "prediction": "Has Insurance" if pred == 1 else "No Insurance",
            "confidence": f"{prob:.1%}",
            "threshold": threshold,
            "recommendation": "High confidence" if (pred == 1 and prob > 0.6) or (pred == 0 and prob < 0.3) else "Medium confidence"
        }
        results.append(result)
    return results


def print_results(results, index_labels=None):
    """Print results in a nice table format."""
    print("\n" + "=" * 70)
    print("PREDICTION RESULTS")
    print("=" * 70)
    print(f"{'#':<4} | {'Prediction':<15} | {'Confidence':<10} | {'Note'}")
    print("-" * 70)
    
    for i, r in enumerate(results):
        label = index_labels[i] if index_labels and i < len(index_labels) else f"Person {i+1}"
        print(f"{label:<4} | {r['prediction']:<15} | {r['confidence']:<10} | {r['recommendation']}")
    
    print("=" * 70)


def batch_predict(input_path, output_path=None):
    """Run batch predictions from CSV file."""
    model, scaler, encoder, feature_names = load_model_and_preprocessors()
    
    # Load input data
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} records from {input_path}")
    
    # Preprocess
    X = preprocess_data(df, scaler, encoder)
    
    # Predict
    predictions, probabilities = predict(model, X, OPTIMAL_THRESHOLD)
    
    # Create results dataframe
    results_df = df.copy()
    results_df["predicted_health_insurance"] = predictions
    results_df["probability"] = probabilities
    results_df["probability_pct"] = (probabilities * 100).round(1)
    
    # Print summary
    print(f"\nPrediction Summary:")
    print(f"  Total: {len(predictions)}")
    print(f"  Has Insurance: {predictions.sum()} ({predictions.mean()*100:.1f}%)")
    print(f"  No Insurance: {len(predictions) - predictions.sum()} ({(1-predictions.mean())*100:.1f}%)")
    
    # Print first 10 results
    results = format_output(predictions, probabilities, OPTIMAL_THRESHOLD)
    index_labels = [f"Row {i+1}" for i in range(min(10, len(results)))]
    print_results(results[:10], index_labels)
    
    # Save if output path provided
    if output_path:
        results_df.to_csv(output_path, index=False)
        print(f"\n✓ Results saved to: {output_path}")
    
    return results_df


def single_predict(person_str):
    """Run single person prediction."""
    model, scaler, encoder, feature_names = load_model_and_preprocessors()
    
    # Parse input
    person_data = parse_person_string(person_str)
    df = pd.DataFrame([person_data])
    
    print(f"\nInput data:")
    for k, v in person_data.items():
        print(f"  {k}: {v}")
    
    # Preprocess
    X = preprocess_data(df, scaler, encoder)
    
    # Predict
    predictions, probabilities = predict(model, X, OPTIMAL_THRESHOLD)
    
    # Display result
    pred = "Has Insurance" if predictions[0] == 1 else "No Insurance"
    conf = probabilities[0]
    
    print(f"\n" + "=" * 50)
    print(f"PREDICTION: {pred}")
    print(f"Confidence: {conf:.1%}")
    print(f"Threshold: {OPTIMAL_THRESHOLD}")
    print(f"=" * 50)
    
    return pred, conf


def interactive_predict():
    """Interactive mode - prompt for each field."""
    model, scaler, encoder, feature_names = load_model_and_preprocessors()
    
    print("\n=== Interactive Prediction Mode ===")
    print("Enter values for each field (or press Enter for defaults)")
    print("Available categories:")
    print(f"  sex: Male, Female")
    print(f"  employment_status: Employed, Self-Employed, Unemployed, Student, Retired")
    print(f"  geographical_zone: North Central, North East, North West, South East, South South, South West")
    print(f"  education_level: No Education, Primary, Secondary, Tertiary, Post-Graduate")
    print("-" * 50)
    
    while True:
        try:
            # Get inputs
            healthcare_needed = input("Healthcare needed (0 or 1) [1]: ") or "1"
            sex = input("Sex (Male/Female) [Male]: ") or "Male"
            age = input("Age (18-80) [35]: ") or "35"
            employment_status = input("Employment status [Employed]: ") or "Employed"
            income = input("Annual income (USD) [50000]: ") or "50000"
            geographical_zone = input("Geographical zone [North Central]: ") or "North Central"
            education_level = input("Education level [Tertiary]: ") or "Tertiary"
            
            # Create dataframe
            df = pd.DataFrame([{
                "healthcare_needed": int(healthcare_needed),
                "sex": sex,
                "age": int(age),
                "employment_status": employment_status,
                "income": int(income),
                "geographical_zone": geographical_zone,
                "education_level": education_level
            }])
            
            # Predict
            X = preprocess_data(df, scaler, encoder)
            predictions, probabilities = predict(model, X, OPTIMAL_THRESHOLD)
            
            pred = "Has Insurance" if predictions[0] == 1 else "No Insurance"
            print(f"\n>>> Prediction: {pred} (confidence: {probabilities[0]:.1%})")
            
            # Ask to continue
            cont = input("\nContinue? (y/n) [y]: ") or "y"
            if cont.lower() != "y":
                break
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Make predictions with trained model")
    parser.add_argument("--input", type=str, help="Input CSV file for batch predictions")
    parser.add_argument("--output", type=str, help="Output CSV file for predictions")
    parser.add_argument("--person", type=str, help="Single person data (comma-separated)")
    parser.add_argument("--interactive", action="store_true", help="Interactive prediction mode")
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_predict()
    elif args.person:
        single_predict(args.person)
    elif args.input:
        batch_predict(args.input, args.output)
    else:
        parser.print_help()
        print("\nExample usage:")
        print("  python3 scripts/06_predict.py --input new_data.csv --output predictions.csv")
        print("  python3 scripts/06_predict.py --person \"1,Male,35,Employed,50000,North West,Tertiary\"")
        print("  python3 scripts/06_predict.py --interactive")


if __name__ == "__main__":
    main()