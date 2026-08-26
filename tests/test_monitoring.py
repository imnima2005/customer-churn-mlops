from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.repositories.prediction_repository import (
    create_prediction_log,
    get_model_monitoring_summary,
    get_monitoring_summary,
)


def create_test_session():
    engine = create_engine("sqlite:///:memory:")

    Base.metadata.create_all(bind=engine)

    test_session_factory = sessionmaker(bind=engine)

    return test_session_factory()


def test_create_prediction_log():
    session = create_test_session()

    try:
        prediction_log = create_prediction_log(
            session,
            model_name="LogisticRegression",
            churn_prediction=1,
            churn_probability=0.82,
            classification_threshold=0.5,
            response_time_ms=12.5,
            input_features={
                "tenure": 12,
                "Contract": "Month-to-month",
            },
        )

        assert prediction_log.id is not None
        assert prediction_log.model_name == "LogisticRegression"
        assert prediction_log.churn_prediction == 1
        assert prediction_log.churn_probability == 0.82
    finally:
        session.close()


def test_monitoring_summary():
    session = create_test_session()

    try:
        create_prediction_log(
            session,
            model_name="LogisticRegression",
            churn_prediction=1,
            churn_probability=0.80,
            classification_threshold=0.5,
            response_time_ms=10.0,
            input_features={"tenure": 5},
        )

        create_prediction_log(
            session,
            model_name="LogisticRegression",
            churn_prediction=0,
            churn_probability=0.20,
            classification_threshold=0.5,
            response_time_ms=20.0,
            input_features={"tenure": 48},
        )

        summary = get_monitoring_summary(
            session,
            last_hours=24,
        )

        assert summary["total_predictions"] == 2
        assert summary["predicted_churn_count"] == 1
        assert summary["predicted_churn_rate"] == 0.5
        assert summary["average_churn_probability"] == 0.5
        assert summary["average_response_time_ms"] == 15.0
    finally:
        session.close()


def test_model_monitoring_summary():
    session = create_test_session()

    try:
        create_prediction_log(
            session,
            model_name="LogisticRegression",
            churn_prediction=1,
            churn_probability=0.70,
            classification_threshold=0.5,
            response_time_ms=8.0,
            input_features={"tenure": 3},
        )

        create_prediction_log(
            session,
            model_name="PyTorch MLP",
            churn_prediction=0,
            churn_probability=0.30,
            classification_threshold=0.5,
            response_time_ms=15.0,
            input_features={"tenure": 36},
        )

        model_summary = get_model_monitoring_summary(
            session,
            last_hours=24,
        )

        assert len(model_summary) == 2
        assert model_summary[0]["model_name"] == "LogisticRegression"
        assert model_summary[1]["model_name"] == "PyTorch MLP"
    finally:
        session.close()
