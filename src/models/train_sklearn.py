from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.load_data import load_raw_data, clean_initial_data
from src.features.build_features import (
    build_preprocessing_pipline,
    split_features_target
)
from src.models.evaluate import (
    evaluate_binary_classifier,
    plot_roc_curve,
    save_metrics
)

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

def get_data_split(test_size: float = 0.2, random_state: int = 42):
    raw_df = load_raw_data()
    cleaned_df = clean_initial_data(raw_df)
    x,y = split_features_target(cleaned_df)

    return train_test_split(
        x,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

def train_and_evaluate_models() -> dict:
    X_train, X_test, y_train, y_test = get_data_split()

    preprocessor = build_preprocessing_pipline()

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    all_results = {}
    best_f1 = -1.0
    best_pipeline = None
    best_model_name = ""

    for name, estimator in models.items():
        print(f"\n--- Training {name} ---")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator)
            ]
        )

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:,1]

        metrics = evaluate_binary_classifier(y_test, y_pred, y_prob)
        all_results[name] = metrics

        print(f"Result for {name}: ")
        print(f" ROC-AUC {metrics['roc_auc']:.4f}")
        print(f" F1_SCORE {metrics['f1_score']:.4f}")
        print(f" Recall {metrics['recall']:.4f}")
        print(f" Precision {metrics['precision']:.4f}")

        save_metrics(metrics, REPORTS_DIR / f"{name}_metrics.json")
        plot_roc_curve(
            y_test.to_numpy(),
            y_prob,
            model_name=name,
            output_path=FIGURES_DIR / f"{name}_roc_curve.png",
        )

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_pipeline = pipeline
            best_model_name = name

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / "best_sklearn_pipeline.joblib"
    joblib.dump(best_pipeline, best_model_path)
    print(f"\n[✓] Best model '{best_model_name}' saved to: {best_model_path}")

    return all_results


if __name__ == "__main__":
    train_and_evaluate_models()