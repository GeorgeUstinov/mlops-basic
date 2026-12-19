import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mlops_basic.docking import dvc_train
from mlops_basic.docking.data import load_dataset, prepare_data
from mlops_basic.docking.inference import DockingPredictor
from mlops_basic.docking.train import evaluate


def test_dvc_training_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "molecules.csv"

    dataset_path.write_text(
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

    output = tmp_path / "artifacts"
    metrics_path = tmp_path / "metrics" / "docking.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dvc_train",
            "--data",
            str(dataset_path),
            "--output",
            str(output),
            "--metrics",
            str(metrics_path),
            "--hidden-dim",
            "16",
            "--epochs",
            "2",
            "--batch-size",
            "4",
        ],
    )

    dvc_train.main()

    assert (output / "model.pt").is_file()
    assert (output / "history.json").is_file()
    assert metrics_path.is_file()

    metrics = json.loads(metrics_path.read_text())

    assert metrics["n_parameters"] == 33121
    assert 1 <= metrics["best_epoch"] <= 2
    assert np.isfinite(metrics["val_mae"])
    assert np.isfinite(metrics["val_rmse"])
    assert np.isfinite(metrics["val_r2"])

    assert "test_rmse" not in metrics

    dataset = load_dataset(dataset_path)
    data = prepare_data(dataset, seed=42)

    predictor = DockingPredictor(output / "model.pt")

    predictions = predictor.predict_many(data.validation.smiles)

    actual_metrics = evaluate(
        data.validation.targets,
        predictions,
    )

    assert actual_metrics["rmse"] == pytest.approx(
        metrics["val_rmse"],
        abs=1e-5,
    )
