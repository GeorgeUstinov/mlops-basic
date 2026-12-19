import json
import sys
from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

from mlops_basic.docking import experiments
from mlops_basic.docking.inference import DockingPredictor
from mlops_basic.docking.train import TrainingConfig


def test_dataset_hash(tmp_path: Path) -> None:
    path = tmp_path / "test.txt"
    path.write_bytes(b"abc")

    assert experiments.get_file_hash(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_git_metadata() -> None:
    git_sha = experiments.get_git_sha()

    assert len(git_sha) in (40, 64)
    assert isinstance(experiments.is_git_dirty(), bool)


def test_mlflow_experiment_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "molecules.csv"

    dataset.write_text(
        "smiles,docking_score\n"
        "CC,-7.0\n"
        "CCC,-7.1\n"
        "CCCC,-7.2\n"
        "CCO,-7.3\n"
        "CCCO,-7.4\n"
        "CCN,-7.5\n"
        "CCCl,-7.6\n"
        "CCBr,-7.7\n"
        "CCF,-7.8\n"
        "c1ccccc1,-8.0\n"
        "Cc1ccccc1,-8.1\n"
        "CC(=O)O,-8.2\n"
        "CCOC,-8.3\n"
        "C1CCCCC1,-8.4\n",
        encoding="utf-8",
    )

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    output = tmp_path / "output"

    monkeypatch.setattr(
        experiments,
        "EXPERIMENTS",
        {
            "test_small": TrainingConfig(
                hidden_dim=8,
                epochs=2,
                batch_size=4,
            ),
            "test_large": TrainingConfig(
                hidden_dim=16,
                epochs=2,
                batch_size=4,
            ),
        },
    )

    previous_uri = mlflow.get_tracking_uri()

    try:
        mlflow.set_tracking_uri(tracking_uri)

        client = MlflowClient(tracking_uri=tracking_uri)

        experiment_id = client.create_experiment(
            "test-docking",
            artifact_location=(tmp_path / "mlartifacts").as_uri(),
        )

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "experiments",
                "--data",
                str(dataset),
                "--output",
                str(output),
                "--tracking-uri",
                tracking_uri,
                "--experiment",
                "test-docking",
            ],
        )

        experiments.main()

        runs = client.search_runs([experiment_id])

        assert len(runs) == 2

        for run in runs:
            assert run.info.status == "FINISHED"
            assert "val_rmse" in run.data.metrics
            assert "hidden_dim" in run.data.params
            assert "git_sha" in run.data.tags
            assert "dataset_sha256" in run.data.tags

        summary = json.loads((output / "summary.json").read_text())

        assert len(summary["experiments"]) == 2

        best = summary["best_run"]

        assert best["val_rmse"] == min(
            run["val_rmse"] for run in summary["experiments"]
        )

        artifacts = client.list_artifacts(
            best["run_id"],
            "training",
        )

        assert "training/model.pt" in {artifact.path for artifact in artifacts}

        download_dir = tmp_path / "downloads"
        download_dir.mkdir()

        model_path = client.download_artifacts(
            best["run_id"],
            "training/model.pt",
            str(download_dir),
        )

        predictor = DockingPredictor(Path(model_path))

        assert isinstance(predictor.predict_one("CCO"), float)

    finally:
        mlflow.set_tracking_uri(previous_uri)
