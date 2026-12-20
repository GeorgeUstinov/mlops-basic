import csv
import json
import sys
from pathlib import Path

import pytest

from mlops_basic.docking.container_train import main
from mlops_basic.docking.onnx_inference import ONNXDockingPredictor


def test_container_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_path = tmp_path / "molecules.csv"
    output_dir = tmp_path / "models"

    smiles = [
        "CC",
        "CCC",
        "CCCC",
        "CCO",
        "CCCO",
        "CCCCO",
        "CCN",
        "CCCN",
        "CCCl",
        "CCBr",
        "CC(=O)O",
        "CC(=O)N",
        "c1ccccc1",
        "c1ccncc1",
        "C1CCCCC1",
        "CCOC",
    ]

    with data_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["smiles", "docking_score"])

        for index, molecule in enumerate(smiles):
            writer.writerow([molecule, -7.0 - index * 0.1])

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "container_train",
            "--data",
            str(data_path),
            "--output",
            str(output_dir),
            "--hidden-dim",
            "16",
            "--epochs",
            "2",
            "--patience",
            "2",
            "--batch-size",
            "4",
            "--seed",
            "42",
        ],
    )

    main()

    assert {path.name for path in output_dir.iterdir()} == {
        "model.onnx",
        "history.json",
        "metrics.json",
        "parity.json",
    }

    parity = json.loads((output_dir / "parity.json").read_text(encoding="utf-8"))

    assert parity["parity_passed"] is True
    assert parity["molecules_checked"] == 3
    assert parity["max_absolute_difference"] <= 1e-5

    predictor = ONNXDockingPredictor(output_dir / "model.onnx")

    predictions = predictor.predict_many(["CCO", "CCN"])

    assert predictions.shape == (2,)
