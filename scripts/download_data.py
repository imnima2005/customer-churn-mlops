from pathlib import Path
import urllib.request

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RAW_DATA_PATH = Path("data/raw/telco_churn.csv")

def download_dataset() -> None:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_PATH.exists():
        print(f"Dataset already exist at: {RAW_DATA_PATH}")
        return

    print(f"Downloading dataset from: {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL,RAW_DATA_PATH)
    print(f"saved dataset successfully to: {RAW_DATA_PATH}")

if __name__ == "__main__":
    download_dataset()