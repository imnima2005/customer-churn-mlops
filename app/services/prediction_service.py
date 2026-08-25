from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from src.models.pytorch_model import ChurnMLP


MODELS_DIR = Path("models")

SKLEARN_MODEL_PATH = MODELS_DIR / "best_sklearn_pipeline.joblib"
PYTORCH_MODEL_PATH = MODELS_DIR / "pytorch_churn_model.pt"
PYTORCH_PREPROCESSOR_PATH = MODELS_DIR / "pytorch_preprocessor.joblib"


class SklearnPredictionService:

    def __init__(
        self,
        model_path: Path = SKLEARN_MODEL_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Scikit-Learn model not found at: {model_path}"
            )

        self.model = joblib.load(model_path)
        self.model_name = (
            self.model.named_steps["classifier"]
            .__class__.__name__
        )
        self.classification_threshold = 0.5

    def predict(
        self,
        customer_data: dict[str, Any],
    ) -> tuple[int, float]:
        features = pd.DataFrame([customer_data])

        probability = float(
            self.model.predict_proba(features)[0, 1]
        )

        prediction = int(
            probability >= self.classification_threshold
        )

        return prediction, probability


class PyTorchPredictionService:

    def __init__(
        self,
        model_path: Path = PYTORCH_MODEL_PATH,
        preprocessor_path: Path = PYTORCH_PREPROCESSOR_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"PyTorch model not found at: {model_path}"
            )

        if not preprocessor_path.exists():
            raise FileNotFoundError(
                "PyTorch preprocessor not found at: "
                f"{preprocessor_path}"
            )

        self.device = torch.device("cpu")

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False,
        )

        self.model = ChurnMLP(
            input_dim=checkpoint["input_dim"],
            hidden_dims=checkpoint["hidden_dims"],
            dropout=checkpoint["dropout"],
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.model.to(self.device)
        self.model.eval()

        self.preprocessor = joblib.load(preprocessor_path)
        self.model_name = "PyTorch MLP"
        self.classification_threshold = float(
            checkpoint.get("classification_threshold", 0.5)
        )

    def predict(
        self,
        customer_data: dict[str, Any],
    ) -> tuple[int, float]:
        features = pd.DataFrame([customer_data])

        transformed_features = self.preprocessor.transform(
            features
        )

        tensor_features = torch.as_tensor(
            np.asarray(transformed_features, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            logits = self.model(tensor_features)
            probability = float(
                torch.sigmoid(logits).item()
            )

        prediction = int(
            probability >= self.classification_threshold
        )

        return prediction, probability
