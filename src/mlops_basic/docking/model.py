from torch import Tensor, nn

from mlops_basic.docking.features import N_FEATURES


class DockingMLP(nn.Module):
    """Predict molecular docking scores from molecular features."""

    def __init__(
        self,
        input_dim: int = N_FEATURES,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features).squeeze(-1)
