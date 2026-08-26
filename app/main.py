from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query, Request

from app.database import SessionLocal, initialize_database
from app.repositories.prediction_repository import (
    create_prediction_log,
    get_model_monitoring_summary,
    get_monitoring_summary,
)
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
    initialize_database()
    print("[OK] Database initialized.")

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
    version="1.1.0",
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


def save_prediction_log(
    *,
    model_name: str,
    prediction: int,
    probability: float,
    threshold: float,
    response_time_ms: float,
    customer_features: dict,
) -> None:
    database_session = SessionLocal()

    try:
        create_prediction_log(
            database_session,
            model_name=model_name,
            churn_prediction=prediction,
            churn_probability=probability,
            classification_threshold=threshold,
            response_time_ms=response_time_ms,
            input_features=customer_features,
        )
    except Exception as error:
        database_session.rollback()

        print(f"[WARNING] Failed to save prediction log: {error}")
    finally:
        database_session.close()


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
        "database": "configured",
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

    customer_data = customer.model_dump()
    start_time = perf_counter()

    prediction, probability = service.predict(customer_data)

    response_time_ms = (
        perf_counter() - start_time
    ) * 1000

    save_prediction_log(
        model_name=service.model_name,
        prediction=prediction,
        probability=probability,
        threshold=service.classification_threshold,
        response_time_ms=response_time_ms,
        customer_features=customer_data,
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

    customer_data = customer.model_dump()
    start_time = perf_counter()

    prediction, probability = service.predict(customer_data)

    response_time_ms = (
        perf_counter() - start_time
    ) * 1000

    save_prediction_log(
        model_name=service.model_name,
        prediction=prediction,
        probability=probability,
        threshold=service.classification_threshold,
        response_time_ms=response_time_ms,
        customer_features=customer_data,
    )

    return get_prediction_response(
        model_name=service.model_name,
        prediction=prediction,
        probability=probability,
        threshold=service.classification_threshold,
    )


@app.get("/monitoring/summary", tags=["Monitoring"])
def monitoring_summary(
    hours: int = Query(default=24, ge=1, le=720),
) -> dict[str, int | float]:
    database_session = SessionLocal()

    try:
        return get_monitoring_summary(
            database_session,
            last_hours=hours,
        )
    finally:
        database_session.close()


@app.get("/monitoring/models", tags=["Monitoring"])
def monitoring_by_model(
    hours: int = Query(default=24, ge=1, le=720),
) -> dict[str, int | list[dict[str, int | float | str]]]:
    database_session = SessionLocal()

    try:
        model_statistics = get_model_monitoring_summary(
            database_session,
            last_hours=hours,
        )

        return {
            "window_hours": hours,
            "models": model_statistics,
        }
    finally:
        database_session.close()
