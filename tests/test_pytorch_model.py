import numpy as np
import pytest
import torch

from src.models.pytorch_model import ChurnDataset, ChurnMLP


def test_churn_dataset():
    features = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype=np.float32,
    )
    targets = np.array([0, 1], dtype=np.float32)

    dataset = ChurnDataset(features, targets)

    assert len(dataset) == 2

    sample_features, sample_target = dataset[0]

    assert sample_features.shape == (3,)
    assert sample_target.shape == (1,)
    assert sample_features.dtype == torch.float32
    assert sample_target.dtype == torch.float32


def test_churn_mlp_output_shape():
    model = ChurnMLP(
        input_dim=10,
        hidden_dims=(16, 8),
        dropout=0.2,
    )

    model.eval()

    batch = torch.randn(4, 10)

    with torch.no_grad():
        output = model(batch)

    assert output.shape == (4, 1)


def test_churn_mlp_produces_valid_probabilities():
    model = ChurnMLP(
        input_dim=5,
        hidden_dims=(8, 4),
    )

    model.eval()

    batch = torch.randn(3, 5)

    with torch.no_grad():
        logits = model(batch)
        probabilities = torch.sigmoid(logits)

    assert torch.all(probabilities >= 0)
    assert torch.all(probabilities <= 1)


def test_churn_mlp_rejects_invalid_input_dimension():
    with pytest.raises(ValueError):
        ChurnMLP(input_dim=0)


def test_churn_mlp_rejects_empty_hidden_layers():
    with pytest.raises(ValueError):
        ChurnMLP(
            input_dim=10,
            hidden_dims=(),
        )
