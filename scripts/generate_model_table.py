import json
from pathlib import Path
from typing import Any


REPORTS = {
    "Logistic Regression": Path(
        "reports/logistic_regression_metrics.json"
    ),
    "Random Forest": Path(
        "reports/random_forest_metrics.json"
    ),
    "PyTorch MLP": Path(
        "reports/pytorch_metrics.json"
    ),
}


def load_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {path}"
        )

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_metric(
    metrics: dict[str, Any],
    *possible_names: str,
) -> float:
    for name in possible_names:
        if name in metrics:
            return float(metrics[name])

    raise KeyError(
        f"None of these keys were found: {possible_names}"
    )


def main() -> None:
    print(
        "| Model | Accuracy | Precision | Recall | "
        "F1-score | ROC-AUC |"
    )
    print(
        "|---|---:|---:|---:|---:|---:|"
    )

    for model_name, report_path in REPORTS.items():
        metrics = load_metrics(report_path)

        accuracy = get_metric(metrics, "accuracy")
        precision = get_metric(metrics, "precision")
        recall = get_metric(metrics, "recall")
        f1_score = get_metric(
            metrics,
            "f1_score",
            "f1",
        )
        roc_auc = get_metric(
            metrics,
            "roc_auc",
            "roc_auc_score",
        )

        print(
            f"| {model_name} "
            f"| {accuracy:.4f} "
            f"| {precision:.4f} "
            f"| {recall:.4f} "
            f"| {f1_score:.4f} "
            f"| {roc_auc:.4f} |"
        )


if __name__ == "__main__":
    main()
