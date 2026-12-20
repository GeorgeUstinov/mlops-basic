import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mlops_basic.docking.inference import DockingPredictor
from mlops_basic.docking.onnx_export import export_checkpoint
from mlops_basic.docking.onnx_inference import ONNXDockingPredictor
from mlops_basic.docking.train import TrainingConfig, run_training


def train_and_export(
    data_path: Path,
    output_dir: Path,
    config: TrainingConfig,
) -> None:
    torch.set_num_threads(2)

    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_dir) as temporary:
        temporary_dir = Path(temporary)

        run_training(
            data_path,
            temporary_dir,
            config,
        )

        checkpoint_path = temporary_dir / "model.pt"
        onnx_path = temporary_dir / "model.onnx"

        export_checkpoint(
            checkpoint_path,
            onnx_path,
        )

        smiles = [
            "CCO",
            "CC(=O)O",
            "c1ccccc1",
        ]

        pytorch_predictor = DockingPredictor(checkpoint_path)
        onnx_predictor = ONNXDockingPredictor(onnx_path)

        expected = pytorch_predictor.predict_many(smiles)
        actual = onnx_predictor.predict_many(smiles)

        np.testing.assert_allclose(
            actual,
            expected,
            atol=1e-5,
            rtol=0,
        )

        parity = {
            "molecules_checked": len(smiles),
            "max_absolute_difference": float(np.max(np.abs(actual - expected))),
            "parity_passed": True,
        }

        (temporary_dir / "parity.json").write_text(
            json.dumps(parity, indent=2) + "\n",
            encoding="utf-8",
        )

        for filename in (
            "metrics.json",
            "history.json",
            "parity.json",
            "model.onnx",
        ):
            (temporary_dir / filename).replace(output_dir / filename)

    print("Training and ONNX export completed.")
    print(f"Model: {output_dir / 'model.onnx'}")
    print(json.dumps(parity, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/docking/molecules.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/models"),
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    config = TrainingConfig(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seed=args.seed,
    )

    train_and_export(
        args.data,
        args.output,
        config,
    )


if __name__ == "__main__":
    main()
