import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mlops_basic.docking.data import (
    FloatArray,
    standardize_features,
)
from mlops_basic.docking.features import (
    canonicalize_smiles,
    featurize,
)
from mlops_basic.docking.model import DockingMLP


class DockingPredictor:
    """Load a trained docking model and predict molecular scores."""

    def __init__(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        config = checkpoint["config"]

        self.model = DockingMLP(
            hidden_dim=config["hidden_dim"],
            dropout=config["dropout"],
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])

        self.model.eval()

        self.descriptor_mean = np.asarray(
            checkpoint["descriptor_mean"],
            dtype=np.float32,
        )

        self.descriptor_scale = np.asarray(
            checkpoint["descriptor_scale"],
            dtype=np.float32,
        )

    def predict_many(self, smiles: list[str]) -> FloatArray:
        """Predict docking scores for multiple molecules."""
        if not smiles:
            raise ValueError("At least one molecule is required")

        features = np.stack([featurize(canonicalize_smiles(value)) for value in smiles])

        features = standardize_features(
            features,
            self.descriptor_mean,
            self.descriptor_scale,
        )

        with torch.inference_mode():
            predictions = self.model(torch.from_numpy(features))

        return predictions.cpu().numpy()

    def predict_one(self, smiles: str) -> float:
        """Predict the docking score of one molecule."""
        return float(self.predict_many([smiles])[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict molecular docking scores")

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/docking/model.pt"),
    )

    parser.add_argument("smiles", nargs="+")

    args = parser.parse_args()

    predictor = DockingPredictor(args.model)
    predictions = predictor.predict_many(args.smiles)

    results = [
        {
            "smiles": smiles,
            "docking_score": round(float(score), 4),
        }
        for smiles, score in zip(args.smiles, predictions)
    ]

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
