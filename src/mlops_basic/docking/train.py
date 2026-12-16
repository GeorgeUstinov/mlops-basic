import argparse
import csv
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mlops_basic.docking.data import (
    Dataset,
    FloatArray,
    PreparedData,
    load_dataset,
    prepare_data,
)
from mlops_basic.docking.model import DockingMLP


@dataclass
class TrainingConfig:
    hidden_dim: int = 128
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 100
    patience: int = 10
    seed: int = 42


@dataclass
class TrainingResult:
    model: DockingMLP
    history: list[dict[str, float | int]]
    best_epoch: int


@torch.no_grad()
def predict(
    model: DockingMLP,
    features: FloatArray,
) -> FloatArray:
    """Run model inference on CPU."""
    model.eval()
    tensor = torch.from_numpy(features)
    return model(tensor).cpu().numpy()


def evaluate(
    targets: FloatArray,
    predictions: FloatArray,
) -> dict[str, float]:
    """Calculate regression metrics."""
    return {
        "mae": float(mean_absolute_error(targets, predictions)),
        "rmse": math.sqrt(mean_squared_error(targets, predictions)),
        "r2": float(r2_score(targets, predictions)),
    }


def fit(
    data: PreparedData,
    config: TrainingConfig,
) -> TrainingResult:
    """Train MLP and restore the best validation checkpoint."""
    torch.manual_seed(config.seed)

    model = DockingMLP(
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    )

    # Start predictions near the mean training score.
    output_layer = model.network[-1]

    if isinstance(output_layer, nn.Linear):
        if output_layer.bias is not None:
            nn.init.constant_(
                output_layer.bias,
                float(data.train.targets.mean()),
            )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=1e-4,
    )

    criterion = nn.MSELoss()

    train_dataset = TensorDataset(
        torch.from_numpy(data.train.features),
        torch.from_numpy(data.train.targets),
    )

    generator = torch.Generator().manual_seed(config.seed)

    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    history: list[dict[str, float | int]] = []

    best_loss = float("inf")
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0

        for features, targets in loader:
            optimizer.zero_grad()

            predictions = model(features)
            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(features)

        train_loss = total_loss / len(data.train)

        validation_predictions = predict(
            model,
            data.validation.features,
        )

        validation_loss = float(
            mean_squared_error(
                data.validation.targets,
                validation_predictions,
            )
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train MSE: {train_loss:.4f} | "
            f"val MSE: {validation_loss:.4f}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    model.eval()

    return TrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
    )


def save_predictions(
    path: Path,
    dataset: Dataset,
    predictions: FloatArray,
) -> None:
    """Save actual and predicted docking scores."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(["smiles", "actual_score", "predicted_score"])

        writer.writerows(zip(dataset.smiles, dataset.targets, predictions))


def run_training(
    data_path: Path,
    output_dir: Path,
    config: TrainingConfig,
) -> None:
    """Run the complete training pipeline."""
    dataset = load_dataset(data_path)
    data = prepare_data(dataset, seed=config.seed)

    print(f"Unique molecules: {len(dataset)}")
    print(f"Train: {len(data.train)}")
    print(f"Validation: {len(data.validation)}")
    print(f"Test: {len(data.test)}")

    result = fit(data, config)

    validation_predictions = predict(
        result.model,
        data.validation.features,
    )

    test_predictions = predict(
        result.model,
        data.test.features,
    )

    baseline_predictions = np.full_like(
        data.test.targets,
        data.train.targets.mean(),
    )

    report = {
        "best_epoch": result.best_epoch,
        "epochs_trained": len(result.history),
        "validation": evaluate(
            data.validation.targets,
            validation_predictions,
        ),
        "test": evaluate(
            data.test.targets,
            test_predictions,
        ),
        "baseline_test": evaluate(
            data.test.targets,
            baseline_predictions,
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": result.model.state_dict(),
            "config": asdict(config),
            "descriptor_mean": data.descriptor_mean.tolist(),
            "descriptor_scale": data.descriptor_scale.tolist(),
        },
        output_dir / "model.pt",
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    (output_dir / "history.json").write_text(
        json.dumps(result.history, indent=2),
        encoding="utf-8",
    )

    save_predictions(
        output_dir / "test_predictions.csv",
        data.test,
        test_predictions,
    )

    print("\nFinal metrics:")
    print(json.dumps(report, indent=2))
    print(f"\nArtifacts saved to: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train docking score regression model")

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/docking/molecules.csv"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/docking"),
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

    run_training(args.data, args.output, config)


if __name__ == "__main__":
    main()
