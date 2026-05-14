# API Documentation

## Starting the Server

```bash
source .venv/bin/activate
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Server runs at: `http://localhost:8000`

## Endpoints

### 1. Root Endpoint
```
GET /
```
Returns API info and available endpoints.

**Response:**
```json
{
  "message": "Health Insurance Prediction API",
  "version": "1.0.0",
  "endpoints": {
    "POST /predict": "Single prediction",
    "POST /predict/batch": "Batch predictions (JSON)",
    "POST /predict/csv": "Batch predictions (CSV file)",
    "GET /health": "Health check"
  }
}
```

### 2. Health Check
```
GET /health
```
Check if model is loaded.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "threshold": 0.35
}
```

### 3. Single Prediction
```
POST /predict
```

**Request Body:**
```json
{
  "healthcare_needed": 1,
  "sex": "Male",
  "age": 35,
  "employment_status": "Employed",
  "income": 50000,
  "geographical_zone": "North West",
  "education_level": "Tertiary"
}
```

**Response:**
```json
{
  "prediction": "No Insurance",
  "has_insurance": false,
  "confidence": 0.302,
  "threshold": 0.35
}
```

### 4. Batch Prediction (JSON)
```
POST /predict/batch
```

**Request Body:**
```json
{
  "people": [
    {
      "healthcare_needed": 1,
      "sex": "Male",
      "age": 35,
      "employment_status": "Employed",
      "income": 50000,
      "geographical_zone": "North West",
      "education_level": "Tertiary"
    }
  ]
}
```

### 5. Batch Prediction (CSV)
```
POST /predict/csv
```
Upload a CSV file for batch predictions.

**Content-Type**: `multipart/form-data`

**CSV Format:**
```csv
healthcare_needed,sex,age,employment_status,income,geographical_zone,education_level
1,Male,35,Employed,50000,North West,Tertiary
0,Female,45,Employed,120000,South West,Post-Graduate
```

## Input Validation

| Field | Type | Required | Constraints |
|-------|------|----------|-------------|
| healthcare_needed | int | Yes | 0 or 1 |
| sex | string | Yes | "Male" or "Female" |
| age | int | Yes | 18-100 |
| employment_status | string | Yes | Employed, Self-Employed, Unemployed, Student, Retired |
| income | int | Yes | >= 0 |
| geographical_zone | string | Yes | North Central, North East, North West, South East, South South, South West |
| education_level | string | Yes | No Education, Primary, Secondary, Tertiary, Post-Graduate |

## Example Usage

### cURL

```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"healthcare_needed": 1, "sex": "Male", "age": 35, "employment_status": "Employed", "income": 50000, "geographical_zone": "North West", "education_level": "Tertiary"}'

# CSV upload
curl -X POST http://localhost:8000/predict/csv \
  -F "file=@data/test_predict.csv"
```

### Python

```python
import requests

url = "http://localhost:8000/predict"
data = {
    "healthcare_needed": 1,
    "sex": "Male",
    "age": 35,
    "employment_status": "Employed",
    "income": 50000,
    "geographical_zone": "North West",
    "education_level": "Tertiary"
}
response = requests.post(url, json=data)
print(response.json())
```