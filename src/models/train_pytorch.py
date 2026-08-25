import copy, json, random

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from src.data.load_data import clean_initial_data, load_raw_data
from src.features.build_features import (
    build_preprocessing_pipline,
    split_features_target
)
from src.models.evaluate import (
    evaluate_binary_classifier,
    plot_roc_curve,
    save_metrics
)
from src.models.pytorch_model import ChurnDataset, ChurnMLP

RANDOM_STATE = 42

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "pytorch_churn_model.pt"
PREPROCESSOR_PATH = MODELS_DIR / "pytorch_preprocessor.joblib"
METRICS_PATH = REPORTS_DIR / "pytorch_metrics.json"
HISTORY_PATH = REPORTS_DIR / "pytorch_training_history.json"
HISTORY_FIGURE_PATH = FIGURES_DIR / "pytorch_training_history.png"
ROC_FIGURE_PATH = FIGURES_DIR / "pytorch_roc_curve.png"


def set_random_seeds(seed:int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_data_splits():
    raw_df = load_raw_data()
    cleaned_df = clean_initial_data(raw_df)

    features, target = split_features_target(cleaned_df)

    x_development, x_test, y_development, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=RANDOM_STATE
    )

    x_train, x_validation, y_train, y_validation = train_test_split(
        x_development,
        y_development,
        test_size=0.20,
        stratify=y_development,
        random_state=RANDOM_STATE
    )

    return (
        x_train,
        x_validation,
        x_test,
        y_train,
        y_validation,
        y_test
    )

def calculate_average_loss(
        model: nn.modules,
        data_loader: DataLoader,
        loss_function: nn.Module,
        device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    number_of_samples = 0

    with torch.no_grad():
        for batch_features, batch_targets in data_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

            logits = model(batch_features)
            loss = loss_function(logits, batch_targets)

            batch_size = batch_features.size(0)
            total_loss =+ loss.item() * batch_size
            number_of_samples += batch_size

    return total_loss / number_of_samples

def predict_probabilities(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Generate positive-class probabilities."""
    model.eval()
    probability_batches = []

    with torch.no_grad():
        for batch_features, _ in data_loader:
            batch_features = batch_features.to(device)

            logits = model(batch_features)
            probabilities = torch.sigmoid(logits)

            probability_batches.append(
                probabilities.cpu().numpy().reshape(-1)
            )

    return np.concatenate(probability_batches)


def plot_training_history(
    history: dict[str, list[float]],
    output_path: Path,
) -> None:
    """Save a plot of training and validation losses."""
    epochs = range(1, len(history["train_loss"]) + 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(
        epochs,
        history["train_loss"],
        label="Training Loss",
        color="royalblue",
    )
    plt.plot(
        epochs,
        history["validation_loss"],
        label="Validation Loss",
        color="darkorange",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("PyTorch Training History")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def train_pytorch_model(
    max_epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    patience: int = 12,
) -> dict[str, Any]:
    """Train, evaluate, and save the PyTorch churn model."""
    set_random_seeds()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    (
        x_train,
        x_validation,
        x_test,
        y_train,
        y_validation,
        y_test,
    ) = get_data_splits()

    print(f"Train samples:      {len(x_train)}")
    print(f"Validation samples: {len(x_validation)}")
    print(f"Test samples:       {len(x_test)}")

    # Fit preprocessing only on the training set.
    preprocessor = build_preprocessing_pipline()

    x_train_processed = preprocessor.fit_transform(
        x_train,
        y_train,
    )
    x_validation_processed = preprocessor.transform(x_validation)
    x_test_processed = preprocessor.transform(x_test)

    x_train_processed = np.asarray(
        x_train_processed,
        dtype=np.float32,
    )
    x_validation_processed = np.asarray(
        x_validation_processed,
        dtype=np.float32,
    )
    x_test_processed = np.asarray(
        x_test_processed,
        dtype=np.float32,
    )

    y_train_array = y_train.to_numpy(dtype=np.float32)
    y_validation_array = y_validation.to_numpy(dtype=np.float32)
    y_test_array = y_test.to_numpy(dtype=np.float32)

    train_dataset = ChurnDataset(
        x_train_processed,
        y_train_array,
    )
    validation_dataset = ChurnDataset(
        x_validation_processed,
        y_validation_array,
    )
    test_dataset = ChurnDataset(
        x_test_processed,
        y_test_array,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    input_dim = x_train_processed.shape[1]
    hidden_dims = (64, 32)
    dropout = 0.25

    model = ChurnMLP(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    negative_count = int((y_train_array == 0).sum())
    positive_count = int((y_train_array == 1).sum())

    positive_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32,
        device=device,
    )

    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    history = {
        "train_loss": [],
        "validation_loss": [],
    }

    best_validation_loss = float("inf")
    best_model_state = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()

        total_train_loss = 0.0
        number_of_train_samples = 0

        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

            optimizer.zero_grad()

            logits = model(batch_features)
            loss = loss_function(logits, batch_targets)

            loss.backward()
            optimizer.step()

            current_batch_size = batch_features.size(0)
            total_train_loss += loss.item() * current_batch_size
            number_of_train_samples += current_batch_size

        train_loss = total_train_loss / number_of_train_samples

        validation_loss = calculate_average_loss(
            model=model,
            data_loader=validation_loader,
            loss_function=loss_function,
            device=device,
        )

        history["train_loss"].append(float(train_loss))
        history["validation_loss"].append(
            float(validation_loss)
        )

        print(
            f"Epoch {epoch:03d}/{max_epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"validation_loss={validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss - 1e-4:
            best_validation_loss = validation_loss
            best_model_state = copy.deepcopy(
                model.state_dict()
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping activated at epoch {epoch}."
            )
            break

    if best_model_state is None:
        raise RuntimeError("No valid model state was produced.")

    model.load_state_dict(best_model_state)

    test_probabilities = predict_probabilities(
        model=model,
        data_loader=test_loader,
        device=device,
    )

    classification_threshold = 0.5

    test_predictions = (
        test_probabilities >= classification_threshold
    ).astype(np.int64)

    metrics = evaluate_binary_classifier(
        y_true=y_test_array.astype(np.int64),
        y_pred=test_predictions,
        y_prob=test_probabilities,
    )

    print("\nPyTorch test metrics:")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = [
        str(name)
        for name in preprocessor.get_feature_names_out()
    ]

    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "input_dim": int(input_dim),
        "hidden_dims": list(hidden_dims),
        "dropout": float(dropout),
        "classification_threshold": float(
            classification_threshold
        ),
        "feature_names": feature_names,
    }

    torch.save(checkpoint, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    save_metrics(metrics, METRICS_PATH)

    with HISTORY_PATH.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    plot_training_history(
        history=history,
        output_path=HISTORY_FIGURE_PATH,
    )

    plot_roc_curve(
        y_true=y_test_array.astype(np.int64),
        y_prob=test_probabilities,
        model_name="PyTorch MLP",
        output_path=ROC_FIGURE_PATH,
    )

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Preprocessor saved to: {PREPROCESSOR_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    train_pytorch_model()