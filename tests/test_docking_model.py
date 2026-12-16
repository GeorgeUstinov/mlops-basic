import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mlops_basic.docking import inference, train
from mlops_basic.docking.data import (
    FloatArray,
    load_dataset,
    prepare_data,
)
from mlops_basic.docking.features import N_FEATURES
from mlops_basic.docking.inference import DockingPredictor
from mlops_basic.docking.model import DockingMLP


@pytest.fixture
def small_dataset(tmp_path: Path) -> Path:
    path = tmp_path / "molecules.csv"

    path.write_text(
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

    return path


# Unit tests


@pytest.mark.parametrize("batch_size", [1, 8])
def test_model_output_shape(batch_size: int) -> None:
    model = DockingMLP()
    features = torch.zeros(batch_size, N_FEATURES)

    predictions = model(features)

    assert predictions.shape == (batch_size,)
    assert torch.isfinite(predictions).all()


def test_deterministic_inference() -> None:
    model = DockingMLP()
    model.eval()

    features = torch.ones(4, N_FEATURES)

    with torch.inference_mode():
        first = model(features)
        second = model(features)

    torch.testing.assert_close(first, second)


def test_regression_metrics() -> None:
    targets = np.asarray([1, 2, 3], dtype=np.float32)
    predicted = np.asarray([1, 2, 4], dtype=np.float32)

    metrics = train.evaluate(targets, predicted)

    assert metrics["mae"] == pytest.approx(1 / 3)
    assert metrics["rmse"] == pytest.approx((1 / 3) ** 0.5)
    assert metrics["r2"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("smiles,docking_score\n", "Dataset is empty"),
        ("smiles,docking_score\nCCO,nan\n", "Invalid docking score"),
        ("smiles,docking_score\ninvalid,-7\n", "Invalid SMILES"),
    ],
)
def test_invalid_dataset(
    tmp_path: Path,
    content: str,
    message: str,
) -> None:
    path = tmp_path / "invalid.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_dataset(path)


# Integration tests


def test_training(small_dataset: Path) -> None:
    torch.set_num_threads(2)

    data = prepare_data(load_dataset(small_dataset))

    config = train.TrainingConfig(
        hidden_dim=16,
        dropout=0.0,
        epochs=3,
        batch_size=4,
        patience=2,
    )

    result = train.fit(data, config)

    assert 1 <= result.best_epoch <= 3
    assert 1 <= len(result.history) <= 3

    predictions = train.predict(
        result.model,
        data.test.features,
    )

    assert predictions.shape == data.test.targets.shape
    assert np.isfinite(predictions).all()


def test_early_stopping(
    small_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = prepare_data(load_dataset(small_dataset))

    def constant_prediction(
        model: DockingMLP,
        features: FloatArray,
    ) -> FloatArray:
        return np.zeros(len(features), dtype=np.float32)

    monkeypatch.setattr(train, "predict", constant_prediction)

    config = train.TrainingConfig(
        hidden_dim=16,
        epochs=10,
        batch_size=4,
        patience=1,
    )

    result = train.fit(data, config)

    assert result.best_epoch == 1
    assert len(result.history) == 2


# End-to-end test


def test_training_and_inference_pipeline(
    small_dataset: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "artifacts"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--data",
            str(small_dataset),
            "--output",
            str(output),
            "--epochs",
            "3",
            "--hidden-dim",
            "16",
            "--batch-size",
            "4",
        ],
    )

    train.main()

    for filename in (
        "model.pt",
        "metrics.json",
        "history.json",
        "test_predictions.csv",
    ):
        assert (output / filename).is_file()

    metrics = json.loads((output / "metrics.json").read_text())

    assert "test" in metrics
    assert "baseline_test" in metrics

    predictor = DockingPredictor(output / "model.pt")

    with (output / "test_predictions.csv").open() as file:
        rows = list(csv.DictReader(file))

    smiles = [row["smiles"] for row in rows]
    expected = [float(row["predicted_score"]) for row in rows]

    actual = predictor.predict_many(smiles)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=1e-5,
    )

    assert predictor.predict_one(smiles[0]) == pytest.approx(
        expected[0],
        abs=1e-5,
    )

    with pytest.raises(ValueError):
        predictor.predict_many([])

    with pytest.raises(ValueError):
        predictor.predict_one("invalid")

    capsys.readouterr()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference",
            "--model",
            str(output / "model.pt"),
            smiles[0],
        ],
    )

    inference.main()

    result = json.loads(capsys.readouterr().out)

    assert len(result) == 1
    assert result[0]["smiles"] == smiles[0]
    assert np.isfinite(result[0]["docking_score"])
