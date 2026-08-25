from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

class ChurnDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray
    ) -> None :
        self.features = torch.as_tensor(
            features,
            dtype=torch.float32
        )
        self.targets = torch.as_tensor(
            features,
            dtype=torch.float32
        ).reshape(-1,1)
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, index: int) -> tuple[torch.tensor, torch.tensor]:
        return self.features[index], self.targets[index]
    
class ChurnMLP(nn.Module):
    def __init__(
        self,
        input_dim:int,
        hidden_dims: Sequence[int] = (64,32),
        dropout: float = 0.25
    ) -> None:
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be greater than zero. ")
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least on layer. ")
        
        layers: list[nn.Module] = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            if hidden_dim <= 0:
                raise ValueError(
                    "all hidden dimensions must be greater than zero. "
                )
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.ReLU(),
                    nn.BatchNorm1d(hidden_dim),
                    nn.Dropout(dropout)
                ]
            )

            previous_dim = hidden_dim
        
        layers.append(nn.Linear(previous_dim, 1))
        self.network = nn.Sequential(*layers)
    
    def forward(self, features:torch.Tensor) -> torch.Tensor:
        return self.network(features)