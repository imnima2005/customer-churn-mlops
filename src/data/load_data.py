"""data ingestion and validation module"""
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path("data/raw/telco_churn.csv")

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

def load_raw_data(filepath:Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"data file not found at '{path}'. run 'python scripts/download_data.py' first."
        )
    df = pd.read_csv(path)

    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"dataset is missing required columns: {missing_cols}")
    return df

def clean_initial_data(df:pd.DataFrame)->pd.DataFrame:
    df = df.copy()

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip(), errors="coerce"
        )
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    
    if "Churn" in df.columns:
        df["Churn"] = (
            df["Churn"].astype(str)
            .str.strip()
            .str.lower()
            .map({
                "yes": 1,
                "no": 0
            })
        )

    return df