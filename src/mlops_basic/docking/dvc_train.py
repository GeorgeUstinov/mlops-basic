import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from mlops_basic.docking.data import load_dataset, prepare_data
from mlops_basic.docking.train import (
    TrainingConfig,
    evaluate,
    fit,
    predict,
)


def run_dvc_training(
    data_path: Path,
    output_dir: Path,
    metrics_path: Path,
    config: TrainingConfig,
) -> None:
    """Train docking MLP and save DVC experiment outputs."""
    dataset = load_dataset(data_path)
    data = prepare_data(dataset, seed=config.seed)

    result = fit(data, config)

    predictions = predict(
        result.model,
        data.validation.features,
    )

    scores = evaluate(
        data.validation.targets,
        predictions,
    )

    metrics = {
        "val_mae": scores["mae"],
        "val_rmse": scores["rmse"],
        "val_r2": scores["r2"],
        "best_epoch": result.best_epoch,
        "epochs_trained": len(result.history),
        "n_parameters": sum(
            parameter.numel()
            for parameter in result.model.parameters()
            if parameter.requires_grad
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": result.model.state_dict(),
            "config": asdict(config),
            "descriptor_mean": data.descriptor_mean.tolist(),
            "descriptor_scale": data.descriptor_scale.tolist(),
        },
        output_dir / "model.pt",
    )

    (output_dir / "history.json").write_text(
        json.dumps(result.history, indent=2),
        encoding="utf-8",
    )

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nDVC experiment metrics:")
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train docking MLP with DVC")

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/docking/molecules.csv"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/docking/dvc"),
    )

    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("metrics/docking.json"),
    )

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    config = TrainingConfig(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
    )

    torch.set_num_threads(2)

    run_dvc_training(
        args.data,
        args.output,
        args.metrics,
        config,
    )


if __name__ == "__main__":
    main()
