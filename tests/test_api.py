from fastapi.testclient import TestClient

from app.main import app


sample_customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 1026.0,
}


def test_root_endpoint():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "Customer Churn Prediction API"
    )


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert "status" in response.json()
    assert "sklearn_model" in response.json()


def test_sklearn_prediction_endpoint():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=sample_customer,
        )

    assert response.status_code == 200

    result = response.json()

    assert result["churn_prediction"] in [0, 1]
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert "model_name" in result


def test_invalid_customer_input_returns_422():
    invalid_customer = sample_customer.copy()
    invalid_customer["Contract"] = "Weekly"

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=invalid_customer,
        )

    assert response.status_code == 422

def test_monitoring_summary_endpoint():
    """Monitoring summary endpoint should return valid metrics."""

    with TestClient(app) as client:
        response = client.get("/monitoring/summary")

    assert response.status_code == 200

    result = response.json()

    assert result["window_hours"] == 24
    assert isinstance(result["total_predictions"], int)
    assert isinstance(result["predicted_churn_count"], int)
    assert 0.0 <= result["predicted_churn_rate"] <= 1.0
    assert 0.0 <= result["average_churn_probability"] <= 1.0
    assert result["average_response_time_ms"] >= 0.0
