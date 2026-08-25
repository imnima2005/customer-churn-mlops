from pathlib import Path
import pandas as pd
from src.data.load_data import clean_initial_data, load_raw_data

REPORT_PATH = Path("reports\data_profile.txt")

def generate_profile() -> None :
    raw_df = load_raw_data()
    df = clean_initial_data(raw_df)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        file.write("CUSTOMER CHURN DATA PROFILE\n")
        file.write("="*40 + "\n\n")

        file.write(f"Rows: {df.shape[0]}\n")
        file.write(f"Columns: {df.shape[1]}\n")

        file.write("Column data types:\n")
        file.write(str(df.dtypes))
        file.write("\n\n")

        file.write("Missing values:\n")
        file.write(str(df.isna().sum()))
        file.write("\n\n")

        file.write("Target Distribution:\n")
        file.write(str(df["Churn"].value_counts()))
        file.write("\n\n")

        file.write("Target Percentage:\n")
        file.write(str(df["Churn"].value_counts(normalize=True).mul(100).round(2)))
        file.write("\n\n")

        file.write("numeric summary:\n")
        file.write(df.describe().to_string())
        file.write("\n\n")

        file.write("category summary:\n")
        file.write(df.describe(include="object").to_string())
    
    print(f"Profile saved to: {REPORT_PATH}")

if __name__ == "__main__":
    generate_profile()