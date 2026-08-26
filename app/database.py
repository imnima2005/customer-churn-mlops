from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.config import DATABASE_URL


class Base(DeclarativeBase):
    pass

connect_arguments = (
    {"check_same_thread": False}
    if DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_arguments,
       
)

SessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
)


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    model_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )

    churn_prediction: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        index=True,
    )

    churn_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    classification_threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    response_time_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    input_features_json: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)
