from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.schemas import (
    CustomerFeatures,
    PredictionResponse,
)
from app.services.prediction_service import (
    PyTorchPredictionService,
    SklearnPredictionService,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sklearn_service = None
    app.state.pytorch_service = None

    try:
        app.state.sklearn_service = SklearnPredictionService()
        print("[OK] Scikit-Learn model loaded.")
    except FileNotFoundError as error:
        print(f"[WARNING] {error}")

    try:
        app.state.pytorch_service = PyTorchPredictionService()
        print("[OK] PyTorch model loaded.")
    except FileNotFoundError as error:
        print(f"[WARNING] {error}")

    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "An end-to-end Machine Learning API for "
        "telecom customer churn prediction."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_prediction_response(
    model_name: str,
    prediction: int,
    probability: float,
    threshold: float,
) -> PredictionResponse:
    label = "Likely to churn" if prediction == 1 else "Likely to stay"

    return PredictionResponse(
        model_name=model_name,
        churn_prediction=prediction,
        churn_label=label,
        churn_probability=round(probability, 4),
        classification_threshold=threshold,
    )


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    return {
        "message": "Customer Churn Prediction API",
        "docs_url": "/docs",
    }


@app.get("/health", tags=["General"])
def health_check(request: Request) -> dict[str, str]:
    sklearn_ready = (
        request.app.state.sklearn_service is not None
    )
    pytorch_ready = (
        request.app.state.pytorch_service is not None
    )

    status = (
        "healthy"
        if sklearn_ready or pytorch_ready
        else "models_unavailable"
    )

    return {
        "status": status,
        "sklearn_model": "ready" if sklearn_ready else "unavailable",
        "pytorch_model": "ready" if pytorch_ready else "unavailable",
    }


@app.get("/model-info", tags=["General"])
def model_info(request: Request) -> dict[str, str | float]:
    service = request.app.state.sklearn_service

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Scikit-Learn model is unavailable.",
        )

    return {
        "model_name": service.model_name,
        "classification_threshold": (
            service.classification_threshold
        ),
        "input_type": "Telco customer service features",
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
def predict_sklearn(
    customer: CustomerFeatures,
    request: Request,
) -> PredictionResponse:
    service = request.app.state.sklearn_service

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Scikit-Learn model is unavailable.",
        )

    prediction, probability = service.predict(
        customer.model_dump()
    )

    return get_prediction_response(
        model_name=service.model_name,
        prediction=prediction,
        probability=probability,
        threshold=service.classification_threshold,
    )


@app.post(
    "/predict/pytorch",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
def predict_pytorch(
    customer: CustomerFeatures,
    request: Request,
) -> PredictionResponse:
    service = request.app.state.pytorch_service

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="PyTorch model is unavailable.",
        )

    prediction, probability = service.predict(
        customer.model_dump()
    )

    return get_prediction_response(
        model_name=service.model_name,
        prediction=prediction,
        probability=probability,
        threshold=service.classification_threshold,
    )
