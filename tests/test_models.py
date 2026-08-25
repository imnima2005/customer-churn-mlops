import numpy as np
from src.models.evaluate import evaluate_binary_classifier

def test_evaluate_binary_classifier_perfect():
    y_true = np.array([0,1,0,1])
    y_pred = np.array([0,1,0,1])
    y_prob = np.array([0.1,0.9,0.2,0.8])

    metrics = evaluate_binary_classifier(y_true, y_pred, y_prob)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"]["tp"] == 2
    assert metrics["confusion_matrix"]["tn"] == 2

def test_evaluate_binary_classifier_imperfect():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_prob = np.array([0.2, 0.7, 0.4, 0.9])

    metrics = evaluate_binary_classifier(y_true, y_pred, y_prob)

    assert 0.0 < metrics["accuracy"] < 1.0
    assert "roc_auc" in metrics
    assert metrics["confusion_matrix"]["fp"] == 1
    assert metrics["confusion_matrix"]["fn"] == 1