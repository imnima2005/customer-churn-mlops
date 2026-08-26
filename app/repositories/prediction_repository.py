import json
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.database import PredictionLog


def create_prediction_log(
    database_session: Session,
    *,
    model_name: str,
    churn_prediction: int,
    churn_probability: float,
    classification_threshold: float,
    response_time_ms: float,
    input_features: dict[str, Any],
) -> PredictionLog:
    prediction_log = PredictionLog(
        model_name=model_name,
        churn_prediction=churn_prediction,
        churn_probability=churn_probability,
        classification_threshold=classification_threshold,
        response_time_ms=response_time_ms,
        input_features_json=json.dumps(input_features),
    )

    database_session.add(prediction_log)
    database_session.commit()
    database_session.refresh(prediction_log)

    return prediction_log


def get_monitoring_summary(
    database_session: Session,
    last_hours: int = 24,
) -> dict[str, int | float | str]:
    start_time = datetime.now(timezone.utc) - timedelta(
        hours=last_hours
    )

    statement = select(
        func.count(PredictionLog.id).label("total_predictions"),
        func.avg(PredictionLog.churn_probability).label(
            "average_churn_probability"
        ),
        func.avg(PredictionLog.response_time_ms).label(
            "average_response_time_ms"
        ),
        func.sum(
            case(
                (
                    PredictionLog.churn_prediction == 1,
                    1,
                ),
                else_=0,
            )
        ).label("predicted_churn_count"),
    ).where(PredictionLog.created_at >= start_time)

    result = database_session.execute(statement).one()

    total_predictions = int(result.total_predictions or 0)
    predicted_churn_count = int(result.predicted_churn_count or 0)

    churn_prediction_rate = (
        predicted_churn_count / total_predictions
        if total_predictions > 0
        else 0.0
    )

    return {
        "window_hours": last_hours,
        "total_predictions": total_predictions,
        "predicted_churn_count": predicted_churn_count,
        "predicted_churn_rate": round(churn_prediction_rate, 4),
        "average_churn_probability": round(
            float(result.average_churn_probability or 0.0),
            4,
        ),
        "average_response_time_ms": round(
            float(result.average_response_time_ms or 0.0),
            2,
        ),
    }


def get_model_monitoring_summary(
    database_session: Session,
    last_hours: int = 24,
) -> list[dict[str, int | float | str]]:
    start_time = datetime.now(timezone.utc) - timedelta(
        hours=last_hours
    )

    statement = (
        select(
            PredictionLog.model_name,
            func.count(PredictionLog.id).label(
                "total_predictions"
            ),
            func.avg(PredictionLog.churn_probability).label(
                "average_churn_probability"
            ),
            func.avg(PredictionLog.response_time_ms).label(
                "average_response_time_ms"
            ),
        )
        .where(PredictionLog.created_at >= start_time)
        .group_by(PredictionLog.model_name)
        .order_by(PredictionLog.model_name)
    )

    results = database_session.execute(statement).all()

    return [
        {
            "model_name": row.model_name,
            "total_predictions": int(row.total_predictions),
            "average_churn_probability": round(
                float(row.average_churn_probability or 0.0),
                4,
            ),
            "average_response_time_ms": round(
                float(row.average_response_time_ms or 0.0),
                2,
            ),
        }
        for row in results
    ]
