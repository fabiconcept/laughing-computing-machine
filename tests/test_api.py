"""
=================================================================
Extensive API Tests for Health Insurance Prediction
=================================================================
"""

import requests
import json

BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint."""
    print("=" * 60)
    print("TEST 1: Health Check")
    print("=" * 60)
    resp = requests.get(f"{BASE_URL}/health")
    print(f"Status: {resp.status_code}")
    print(f"Response: {resp.json()}")
    assert resp.status_code == 200
    print("✓ PASSED\n")

def test_root():
    """Test root endpoint."""
    print("=" * 60)
    print("TEST 2: Root Endpoint")
    print("=" * 60)
    resp = requests.get(f"{BASE_URL}/")
    print(f"Status: {resp.status_code}")
    print(f"Response: {resp.json()}")
    assert resp.status_code == 200
    print("✓ PASSED\n")

def test_single_predict_high_income():
    """Test single prediction - high income (should have insurance)."""
    print("=" * 60)
    print("TEST 3: Single Prediction - High Income")
    print("=" * 60)
    data = {
        "healthcare_needed": 0,
        "sex": "Male",
        "age": 45,
        "employment_status": "Employed",
        "income": 120000,
        "geographical_zone": "South West",
        "education_level": "Post-Graduate"
    }
    resp = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {resp.status_code}")
    result = resp.json()
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2%}")
    assert resp.status_code == 200
    assert result['has_insurance'] == True
    print("✓ PASSED (Correctly predicted: Has Insurance)\n")

def test_single_predict_low_income():
    """Test single prediction - low income (should not have insurance)."""
    print("=" * 60)
    print("TEST 4: Single Prediction - Low Income")
    print("=" * 60)
    data = {
        "healthcare_needed": 1,
        "sex": "Female",
        "age": 25,
        "employment_status": "Unemployed",
        "income": 10000,
        "geographical_zone": "North East",
        "education_level": "No Education"
    }
    resp = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {resp.status_code}")
    result = resp.json()
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2%}")
    assert resp.status_code == 200
    assert result['has_insurance'] == False
    print("✓ PASSED (Correctly predicted: No Insurance)\n")

def test_single_predict_boundary():
    """Test single prediction - boundary case (median income)."""
    print("=" * 60)
    print("TEST 5: Single Prediction - Boundary Case")
    print("=" * 60)
    data = {
        "healthcare_needed": 0,
        "sex": "Female",
        "age": 35,
        "employment_status": "Employed",
        "income": 50000,
        "geographical_zone": "North Central",
        "education_level": "Secondary"
    }
    resp = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {resp.status_code}")
    result = resp.json()
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Threshold: {result['threshold']}")
    assert resp.status_code == 200
    print("✓ PASSED\n")

def test_batch_predict():
    """Test batch prediction."""
    print("=" * 60)
    print("TEST 6: Batch Prediction")
    print("=" * 60)
    data = {
        "people": [
            {"healthcare_needed": 1, "sex": "Male", "age": 35, "employment_status": "Employed", "income": 50000, "geographical_zone": "North West", "education_level": "Tertiary"},
            {"healthcare_needed": 0, "sex": "Female", "age": 45, "employment_status": "Employed", "income": 120000, "geographical_zone": "South West", "education_level": "Post-Graduate"},
            {"healthcare_needed": 1, "sex": "Male", "age": 25, "employment_status": "Student", "income": 15000, "geographical_zone": "South East", "education_level": "Secondary"},
            {"healthcare_needed": 0, "sex": "Female", "age": 60, "employment_status": "Retired", "income": 25000, "geographical_zone": "North Central", "education_level": "Primary"},
            {"healthcare_needed": 1, "sex": "Male", "age": 40, "employment_status": "Self-Employed", "income": 80000, "geographical_zone": "South South", "education_level": "Tertiary"}
        ]
    }
    resp = requests.post(f"{BASE_URL}/predict/batch", json=data)
    print(f"Status: {resp.status_code}")
    result = resp.json()
    print(f"Total: {result['total']}")
    print(f"Predictions:")
    for p in result['predictions']:
        print(f"  - {p['prediction']} (confidence: {p['confidence']:.2%})")
    assert resp.status_code == 200
    assert result['total'] == 5
    print("✓ PASSED\n")

def test_all_employment_statuses():
    """Test all employment statuses."""
    print("=" * 60)
    print("TEST 7: All Employment Statuses")
    print("=" * 60)
    employment_statuses = ["Employed", "Self-Employed", "Unemployed", "Student", "Retired"]
    
    for emp in employment_statuses:
        data = {
            "healthcare_needed": 0,
            "sex": "Male",
            "age": 35,
            "employment_status": emp,
            "income": 60000,
            "geographical_zone": "North Central",
            "education_level": "Tertiary"
        }
        resp = requests.post(f"{BASE_URL}/predict", json=data)
        result = resp.json()
        print(f"  {emp}: {result['prediction']} ({result['confidence']:.2%})")
    
    print("✓ PASSED\n")

def test_all_zones():
    """Test all geographical zones."""
    print("=" * 60)
    print("TEST 8: All Geographical Zones")
    print("=" * 60)
    zones = ["North Central", "North East", "North West", "South East", "South South", "South West"]
    
    for zone in zones:
        data = {
            "healthcare_needed": 0,
            "sex": "Male",
            "age": 35,
            "employment_status": "Employed",
            "income": 60000,
            "geographical_zone": zone,
            "education_level": "Tertiary"
        }
        resp = requests.post(f"{BASE_URL}/predict", json=data)
        result = resp.json()
        print(f"  {zone}: {result['prediction']} ({result['confidence']:.2%})")
    
    print("✓ PASSED\n")

def test_all_education_levels():
    """Test all education levels."""
    print("=" * 60)
    print("TEST 9: All Education Levels")
    print("=" * 60)
    education_levels = ["No Education", "Primary", "Secondary", "Tertiary", "Post-Graduate"]
    
    for edu in education_levels:
        data = {
            "healthcare_needed": 0,
            "sex": "Male",
            "age": 35,
            "employment_status": "Employed",
            "income": 60000,
            "geographical_zone": "North Central",
            "education_level": edu
        }
        resp = requests.post(f"{BASE_URL}/predict", json=data)
        result = resp.json()
        print(f"  {edu}: {result['prediction']} ({result['confidence']:.2%})")
    
    print("✓ PASSED\n")

def test_age_range():
    """Test different age ranges."""
    print("=" * 60)
    print("TEST 10: Age Range Test")
    print("=" * 60)
    ages = [18, 25, 35, 45, 55, 65, 80]
    
    for age in ages:
        data = {
            "healthcare_needed": 0,
            "sex": "Male",
            "age": age,
            "employment_status": "Employed",
            "income": 60000,
            "geographical_zone": "North Central",
            "education_level": "Tertiary"
        }
        resp = requests.post(f"{BASE_URL}/predict", json=data)
        result = resp.json()
        print(f"  Age {age}: {result['prediction']} ({result['confidence']:.2%})")
    
    print("✓ PASSED\n")

def test_invalid_input():
    """Test invalid input handling."""
    print("=" * 60)
    print("TEST 11: Invalid Input (Missing Fields)")
    print("=" * 60)
    data = {
        "healthcare_needed": 1,
        "sex": "Male"
        # Missing other fields
    }
    resp = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {resp.status_code}")
    assert resp.status_code == 422  # Validation error
    print("✓ PASSED (Correctly rejected invalid input)\n")

def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("RUNNING EXTENSIVE API TESTS")
    print("=" * 60 + "\n")
    
    try:
        test_root()
        test_health()
        test_single_predict_high_income()
        test_single_predict_low_income()
        test_single_predict_boundary()
        test_batch_predict()
        test_all_employment_statuses()
        test_all_zones()
        test_all_education_levels()
        test_age_range()
        test_invalid_input()
        
        print("=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        raise

if __name__ == "__main__":
    run_all_tests()