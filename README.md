# Customer Churn Prediction — End-to-End ML System

[![CI](https://github.com/<YOUR_USERNAME>/<REPOSITORY_NAME>/actions/workflows/ci.yml/badge.svg)](https://github.com/<YOUR_USERNAME>/<REPOSITORY_NAME>/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP-EE4C2C)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end machine learning system for predicting telecom customer
churn. The project covers data preparation, exploratory data analysis,
leakage-safe preprocessing, classical machine learning, deep learning,
REST API deployment, SQL-based prediction logging, operational
monitoring, Docker, automated testing, and continuous integration.

## Demo

![API demo](docs/demo/api-demo.gif)

## Key Features

- Reproducible data download and preparation
- Exploratory data analysis for customer churn patterns
- Leakage-safe preprocessing with `Pipeline` and `ColumnTransformer`
- Logistic Regression and Random Forest baselines
- PyTorch multilayer perceptron
- Class-imbalance handling with class weighting and `pos_weight`
- Train, validation, and test separation
- Early stopping for neural-network training
- Evaluation using Precision, Recall, F1-score, and ROC-AUC
- FastAPI inference service with Pydantic validation
- Scikit-Learn and PyTorch prediction endpoints
- Prediction logging with SQLAlchemy
- SQLite support and SQL Server compatibility
- Operational monitoring endpoints
- Automated tests and GitHub Actions CI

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

## System Architecture
```mermaid
flowchart LR
A[Telco Churn Dataset] --> B[Data Cleaning]
B --> C[EDA]
B --> D[Feature Pipeline]

D --> E[Logistic Regression]
D --> F[Random Forest]
D --> G[PyTorch MLP]

E --> H[Model Evaluation]
F --> H
G --> H

H --> I[Saved Model Artifacts]

I --> J[FastAPI]
J --> K[Scikit-Learn Endpoint]
J --> L[PyTorch Endpoint]

K --> M[Prediction Logging]
L --> M

M --> N[(SQLite / SQL Server)]
N --> O[Monitoring Endpoints]

J --> P[Docker Container]
P --> Q[GitHub Actions CI]
```
The preprocessing pipeline is fitted only on the training data. The
validation and test sets are transformed without refitting, preventing
data leakage.

## Model Performance
| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |    
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8416 |
| Random Forest | 0.7551 | 0.5258 | 0.7888 | 0.6310 | 0.8411 |
| PyTorch MLP | 0.3875 | 0.2687 | 0.7594 | 0.3969 | 0.5420 |

The final production candidate is selected based on the trade-off
between churn recall, F1-score, ROC-AUC, interpretability, inference
latency, and operational complexity.
A neural network does not necessarily outperform classical models on a
small tabular dataset. The PyTorch implementation demonstrates a full
deep-learning workflow, while the simpler Scikit-Learn model can be a
better production choice when it provides comparable performance.

## Project Structure
```text
app/        # FastAPI application
data/       # Raw and processed datasets
models/     # Serialized trained models
notebooks/  # Exploratory data analysis
reports/    # Generated figures and evaluation reports
src/        # Core source code
tests/      # Automated tests
```

## Dataset
The project uses the IBM Telco Customer Churn dataset. It contains
customer demographic information, subscribed services, contract
details, billing information, and the target variable Churn.

The target is converted to a binary value:

- 0: customer stayed
- 1: customer churned

## Run the API Locally
`uvicorn app.main:app --reload`
- Swagger UI: http://127.0.0.1:8000/docs

## API Endpoints

Method	Endpoint	Description
GET	- /	- API information
GET	- /health -	Process and service health
GET	- /ready - 	Primary-model readiness
GET	- /model-info -	Deployed model information
POST - /predict	- Scikit-Learn prediction
POST - /predict/pytorch	- PyTorch prediction
GET - /monitoring/summary - Aggregate monitoring summary
GET	- /monitoring/models - Per-model monitoring summary


## Prediction Example
Request:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
"TotalCharges": 1026.0
  }'
```

## example response
```json
{
  "model_name": "LogisticRegression",
  "churn_prediction": 1,
  "churn_label": "Likely to churn",
  "churn_probability": 0.7421,
  "classification_threshold": 0.5
}
```

## system architecture
```mermain
Dataset
   ↓
Cleaning and EDA
   ↓
Preprocessing Pipeline
   ↓
Scikit-Learn / PyTorch
   ↓
Evaluation and Saved Artifacts
   ↓
FastAPI
   ↓
SQL Prediction Logging
   ↓
Monitoring
   ↓
Docker and CI
```

## Training and Evaluation

### PyTorch training history

![PyTorch training history](reports/figures/pytorch_training_history.png)

### ROC curve

![PyTorch ROC curve](reports/figures/pytorch_roc_curve.png)