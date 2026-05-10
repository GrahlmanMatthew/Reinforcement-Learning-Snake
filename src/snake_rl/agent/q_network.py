from __future__ import annotations

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """MLP mapping the 11-feature state vector to Q-values for 3 actions."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(11, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
