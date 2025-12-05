import requests

API_URL = "http://localhost:8000"

def test_health():
    response = requests.get(f"{API_URL}/health")
    assert response.status_code == 200
    print("✓ Health check passed")

def test_predict_high_risk():
    data = {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.50, "TotalCharges": 95.50
    }
    
    response = requests.post(f"{API_URL}/predict", json=data)
    assert response.status_code == 200
    result = response.json()
    print(f"✓ High risk prediction: {result['churn_prediction']} ({result['churn_probability']:.2%})")

def test_predict_low_risk():
    data = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
        "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "Fiber optic", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
        "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 105.00, 
        "TotalCharges": 6300.00
    }
    
    response = requests.post(f"{API_URL}/predict", json=data)
    assert response.status_code == 200
    result = response.json()
    print(f"✓ Low risk prediction: {result['churn_prediction']} ({result['churn_probability']:.2%})")

if __name__ == "__main__":
    try:
        print("Running API tests...")
        test_health()
        test_predict_high_risk()
        test_predict_low_risk()
        print("\nAll tests passed!")
    except AssertionError as e:
        print(f"Test failed: {e}")
    except requests.exceptions.ConnectionError:
        print("Error: API is not running. Start it with: python app.py")
    except Exception as e:
        print(f"Error: {e}")
