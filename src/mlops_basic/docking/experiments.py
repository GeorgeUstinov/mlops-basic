import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import mlflow
import torch
from rdkit import rdBase

from mlops_basic.docking.data import load_dataset, prepare_data
from mlops_basic.docking.train import (
    TrainingConfig,
    evaluate,
    fit,
    predict,
)

EXPERIMENTS = {
    "baseline": TrainingConfig(
        hidden_dim=128,
        dropout=0.2,
        learning_rate=0.001,
    ),
    "small_mlp": TrainingConfig(
        hidden_dim=32,
        dropout=0.2,
        learning_rate=0.001,
    ),
    "higher_dropout": TrainingConfig(
        hidden_dim=32,
        dropout=0.4,
        learning_rate=0.001,
    ),
    "lower_lr": TrainingConfig(
        hidden_dim=32,
        dropout=0.4,
        learning_rate=0.0003,
    ),
}


def get_git_sha() -> str:
    """Return the current Git commit SHA."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip()


def is_git_dirty() -> bool:
    """Check whether the working tree has uncommitted changes."""
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )

    return bool(result.stdout.strip())


def get_file_hash(path: Path) -> str:
    """Calculate SHA-256 hash of a dataset."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_experiments(
    data_path: Path,
    output_dir: Path,
    tracking_uri: str,
    experiment_name: str,
) -> None:
    """Train and compare MLP configurations with MLflow."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    torch.set_num_threads(2)

    git_sha = get_git_sha()
    git_dirty = is_git_dirty()
    data_hash = get_file_hash(data_path)

    dataset = load_dataset(data_path)
    data = prepare_data(dataset, seed=42)

    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, str | float | int]] = []

    for name, config in EXPERIMENTS.items():
        print(f"\n{'=' * 60}")
        print(f"Experiment: {name}")
        print(f"{'=' * 60}")

        with mlflow.start_run(run_name=name) as run:
            run_id = run.info.run_id

            mlflow.log_params(asdict(config))

            mlflow.log_params(
                {
                    "n_features": dataset.features.shape[1],
                    "n_molecules": len(dataset),
                    "n_train": len(data.train),
                    "n_validation": len(data.validation),
                    "n_test": len(data.test),
                    "weight_decay": 1e-4,
                    "device": "cpu",
                }
            )

            mlflow.set_tags(
                {
                    "git_sha": git_sha,
                    "git_dirty": str(git_dirty),
                    "dataset_sha256": data_hash,
                    "dataset_path": str(data_path),
                    "torch_version": str(torch.__version__),
                    "rdkit_version": rdBase.rdkitVersion,
                    "mlflow_version": mlflow.__version__,
                }
            )

            start = time.perf_counter()

            result = fit(data, config)

            training_time = time.perf_counter() - start

            for row in result.history:
                mlflow.log_metrics(
                    {
                        "train_mse": float(row["train_loss"]),
                        "validation_mse": float(row["validation_loss"]),
                    },
                    step=int(row["epoch"]),
                )

            predictions = predict(
                result.model,
                data.validation.features,
            )

            metrics = evaluate(
                data.validation.targets,
                predictions,
            )

            n_parameters = sum(
                parameter.numel()
                for parameter in result.model.parameters()
                if parameter.requires_grad
            )

            final_metrics = {
                "val_mae": metrics["mae"],
                "val_rmse": metrics["rmse"],
                "val_r2": metrics["r2"],
                "best_epoch": result.best_epoch,
                "epochs_trained": len(result.history),
                "training_time_seconds": training_time,
                "n_parameters": n_parameters,
            }

            mlflow.log_metrics(final_metrics)

            run_dir = output_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            torch.save(
                {
                    "model_state_dict": result.model.state_dict(),
                    "config": asdict(config),
                    "descriptor_mean": data.descriptor_mean.tolist(),
                    "descriptor_scale": data.descriptor_scale.tolist(),
                },
                run_dir / "model.pt",
            )

            (run_dir / "history.json").write_text(
                json.dumps(result.history, indent=2),
                encoding="utf-8",
            )

            (run_dir / "metrics.json").write_text(
                json.dumps(final_metrics, indent=2),
                encoding="utf-8",
            )

            (run_dir / "config.json").write_text(
                json.dumps(asdict(config), indent=2),
                encoding="utf-8",
            )

            mlflow.log_artifacts(
                str(run_dir),
                artifact_path="training",
            )

            summaries.append(
                {
                    "name": name,
                    "run_id": run_id,
                    **final_metrics,
                }
            )

    summaries.sort(key=lambda row: float(row["val_rmse"]))

    best_run = summaries[0]

    summary = {
        "dataset_sha256": data_hash,
        "git_sha": git_sha,
        "experiments": summaries,
        "best_run": best_run,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nExperiment comparison:")
    print(json.dumps(summaries, indent=2))

    print("\nBest configuration:")
    print(json.dumps(best_run, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run docking MLP experiments with MLflow"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/docking/molecules.csv"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/docking/experiments"),
    )

    parser.add_argument(
        "--tracking-uri",
        default="http://127.0.0.1:5000",
    )

    parser.add_argument(
        "--experiment",
        default="docking-score-mlp",
    )

    args = parser.parse_args()

    run_experiments(
        args.data,
        args.output,
        args.tracking_uri,
        args.experiment,
    )


if __name__ == "__main__":
    main()
