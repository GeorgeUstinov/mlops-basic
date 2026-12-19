import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from mlops_basic.docking.features import (
    N_FEATURES,
    canonicalize_smiles,
    featurize,
)

FloatArray = NDArray[np.float32]


class ONNXDockingPredictor:
    """Run molecular docking score inference using ONNX Runtime."""

    def __init__(self, model_path: Path) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def predict_features(
        self,
        features: FloatArray,
    ) -> FloatArray:
        """Predict from raw, unstandardized molecular features."""
        if features.ndim != 2 or features.shape[1] != N_FEATURES:
            raise ValueError(f"Expected shape (N, {N_FEATURES})")

        if len(features) == 0:
            raise ValueError("At least one molecule is required")

        if not np.isfinite(features).all():
            raise ValueError("Features must be finite")

        results = self.session.run(
            ["docking_score"],
            {
                "features": np.asarray(
                    features,
                    dtype=np.float32,
                )
            },
        )

        return np.asarray(results[0], dtype=np.float32)

    def predict_many(self, smiles: list[str]) -> FloatArray:
        if not smiles:
            raise ValueError("At least one molecule is required")

        features = np.stack([featurize(canonicalize_smiles(value)) for value in smiles])

        return self.predict_features(features)

    def predict_one(self, smiles: str) -> float:
        return float(self.predict_many([smiles])[0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict docking scores using ONNX Runtime"
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/docking/onnx/baseline/model.onnx"),
    )

    parser.add_argument("smiles", nargs="+")

    args = parser.parse_args()

    predictor = ONNXDockingPredictor(args.model)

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
