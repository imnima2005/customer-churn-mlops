import pandas as pd
from src.data.load_data import clean_initial_data, load_raw_data

def test_load_raw_data_shape():
    df = load_raw_data()
    assert not df.empty
    assert "Churn" in df.columns
    assert len(df)>5000

def test_clean_initial_data():
    sample_data = pd.DataFrame(
        {
        "customerID": ["1234", "5678"],
        "gender": ["Female", "Male"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["No", "No"],
        "tenure": [1, 0],
        "PhoneService": ["No", "Yes"],
        "MultipleLines": ["No", "No"],
        "InternetService": ["DSL", "Fiber optic"],
        "OnlineSecurity": ["No", "No"],
        "OnlineBackup": ["No", "No"],
        "DeviceProtection": ["No", "No"],
        "TechSupport": ["No", "No"],
        "StreamingTV": ["No", "No"],
        "StreamingMovies": ["No", "No"],
        "Contract": ["Month-to-month", "One year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check"],
        "MonthlyCharges": [29.85, 56.95],
        "TotalCharges": ["29.85", " "],
        "Churn": ["No", "Yes"],
        }
    )

    cleaned = clean_initial_data(sample_data)
    assert "customerID" not in cleaned.columns
    assert cleaned["TotalCharges"].dtype in ["float64", "float32"]
    assert cleaned["TotalCharges"].iloc[1] == 0.0
    assert cleaned["Churn"].tolist() == [0, 1]