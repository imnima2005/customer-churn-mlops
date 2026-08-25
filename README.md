# Customer Churn Prediction MLOps

An end-to-end Machine Learning project for predicting customer churn.

## Project Goals

- Clean, validate, and analyze real-world customer data
- Train and compare Machine Learning and PyTorch models
- Evaluate models using business-relevant metrics
- Serve predictions through a FastAPI REST API
- Store prediction logs in SQL Server
- Monitor prediction behavior and potential data drift

## Tech Stack

- Python
- Pandas, NumPy, Scikit-learn
- PyTorch
- FastAPI
- SQL Server
- Pytest
- Docker

## Project Structure
```text
app/        # FastAPI application
data/       # Raw and processed datasets
models/     # Serialized trained models
notebooks/  # Exploratory data analysis
reports/    # Generated figures and evaluation reports
src/        # Core source code
sql/        # SQL Server scripts
tests/      # Automated tests
