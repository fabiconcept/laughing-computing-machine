"""
=================================================================
Test 12: CSV File Upload
=================================================================
"""

import requests

BASE_URL = "http://localhost:8000"

def test_csv_upload():
    print("=" * 60)
    print("TEST 12: CSV File Upload")
    print("=" * 60)
    
    # Create test CSV
    csv_content = """healthcare_needed,sex,age,employment_status,income,geographical_zone,education_level
1,Male,35,Employed,50000,North West,Tertiary
0,Female,45,Employed,120000,South West,Post-Graduate
1,Male,25,Student,15000,South East,Secondary
"""
    
    with open('/tmp/test_upload.csv', 'w') as f:
        f.write(csv_content)
    
    with open('/tmp/test_upload.csv', 'rb') as f:
        resp = requests.post(f"{BASE_URL}/predict/csv", files={"file": f})
    
    print(f"Status: {resp.status_code}")
    result = resp.json()
    print(f"Total: {result['total']}")
    print(f"Has Insurance: {result['has_insurance_count']}")
    print(f"No Insurance: {result['no_insurance_count']}")
    
    assert resp.status_code == 200
    assert result['total'] == 3
    print("✓ PASSED\n")

if __name__ == "__main__":
    test_csv_upload()