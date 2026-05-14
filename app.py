"""
=================================================================
FastAPI Application for Health Insurance Prediction
=================================================================

Run with: uvicorn app:app --reload --port 8000
=================================================================
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from typing import List, Optional
import io

# Configuration
MODEL_DIR = Path(__file__).parent / "models"
DATA_DIR = Path(__file__).parent / "data" / "preprocessed"

# Column definitions
NUMERIC_FEATURES = ["healthcare_needed", "age", "income"]
CATEGORICAL_FEATURES = ["sex", "employment_status", "geographical_zone", "education_level"]

# Optimal threshold from training
OPTIMAL_THRESHOLD = 0.35

app = FastAPI(
    title="Health Insurance Prediction API",
    description="ML model to predict whether a person has health insurance",
    version="1.0.0"
)

# Global variables for model and preprocessors
model = None
scaler = None
encoder = None


class PersonInput(BaseModel):
    """Single person prediction input."""
    healthcare_needed: int = Field(..., description="Whether person needed healthcare (0 or 1)", ge=0, le=1)
    sex: str = Field(..., description="Gender (Male or Female)")
    age: int = Field(..., description="Age (18-80)", ge=18, le=100)
    employment_status: str = Field(..., description="Employment status")
    income: int = Field(..., description="Annual income in USD", ge=0)
    geographical_zone: str = Field(..., description="Geographical zone")
    education_level: str = Field(..., description="Education level")


class PredictionOutput(BaseModel):
    """Single prediction output."""
    prediction: str
    has_insurance: bool
    confidence: float
    threshold: float


class BatchPredictionInput(BaseModel):
    """Batch prediction input (JSON array)."""
    people: List[PersonInput]


@app.on_event("startup")
async def load_model():
    """Load model and preprocessors on startup."""
    global model, scaler, encoder
    
    with open(MODEL_DIR / "best_model.pkl", "rb") as f:
        model = pickle.load(f)
    
    with open(DATA_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    with open(DATA_DIR / "encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    
    print("✓ Model and preprocessors loaded")


def preprocess_person(person: PersonInput) -> np.ndarray:
    """Preprocess single person data."""
    # Create dataframe
    df = pd.DataFrame([person.dict()])
    
    # Ensure correct types
    for col in NUMERIC_FEATURES:
        df[col] = df[col].astype(float)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)
    
    # Transform
    X_num = scaler.transform(df[NUMERIC_FEATURES])
    X_cat = encoder.transform(df[CATEGORICAL_FEATURES])
    
    return np.hstack([X_num, X_cat])


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Health Insurance Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Single prediction",
            "POST /predict/batch": "Batch predictions (JSON)",
            "POST /predict/csv": "Batch predictions (CSV file)",
            "GET /health": "Health check"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "threshold": OPTIMAL_THRESHOLD
    }


@app.post("/predict", response_model=PredictionOutput)
async def predict_single(person: PersonInput):
    """Predict health insurance for a single person."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Preprocess
        X = preprocess_person(person)
        
        # Predict
        proba = model.predict_proba(X)[0, 1]
        has_insurance = proba >= OPTIMAL_THRESHOLD
        
        return PredictionOutput(
            prediction="Has Insurance" if has_insurance else "No Insurance",
            has_insurance=has_insurance,
            confidence=proba,
            threshold=OPTIMAL_THRESHOLD
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
async def predict_batch(people: BatchPredictionInput):
    """Predict health insurance for multiple people."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        results = []
        
        for person in people.people:
            X = preprocess_person(person)
            proba = float(model.predict_proba(X)[0, 1])
            has_insurance = bool(proba >= OPTIMAL_THRESHOLD)
            
            results.append({
                "prediction": "Has Insurance" if has_insurance else "No Insurance",
                "has_insurance": has_insurance,
                "confidence": round(proba, 4)
            })
        
        return {
            "total": len(results),
            "predictions": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    """Predict health insurance from CSV file upload."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Validate columns
        required_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise HTTPException(status_code=400, detail=f"Missing columns: {missing}")
        
        # Preprocess
        for col in NUMERIC_FEATURES:
            df[col] = df[col].astype(float)
        for col in CATEGORICAL_FEATURES:
            df[col] = df[col].astype(str)
        
        X_num = scaler.transform(df[NUMERIC_FEATURES])
        X_cat = encoder.transform(df[CATEGORICAL_FEATURES])
        X = np.hstack([X_num, X_cat])
        
        # Predict
        probabilities = model.predict_proba(X)[:, 1]
        predictions = (probabilities >= OPTIMAL_THRESHOLD).astype(int)
        
        # Create results
        results_df = df.copy()
        results_df["predicted_health_insurance"] = predictions
        results_df["probability"] = probabilities.round(4)
        
        return JSONResponse({
            "total": len(results_df),
            "has_insurance_count": int(predictions.sum()),
            "no_insurance_count": int(len(predictions) - predictions.sum()),
            "results": results_df.to_dict(orient="records")
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)