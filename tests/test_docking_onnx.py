from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from mlops_basic.docking.features import N_FEATURES
from mlops_basic.docking.inference import DockingPredictor
from mlops_basic.docking.model import DockingMLP
from mlops_basic.docking.onnx_export import export_checkpoint
from mlops_basic.docking.onnx_inference import ONNXDockingPredictor


@pytest.fixture(scope="module")
def exported_models(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("onnx_models")
    checkpoint_path = folder / "model.pt"
    onnx_path = folder / "model.onnx"

    torch.manual_seed(42)

    model = DockingMLP(
        input_dim=N_FEATURES,
        hidden_dim=16,
        dropout=0.2,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "hidden_dim": 16,
                "dropout": 0.2,
            },
            "descriptor_mean": [2.0] * 12,
            "descriptor_scale": [3.0] * 12,
        },
        checkpoint_path,
    )

    export_checkpoint(checkpoint_path, onnx_path)

    return checkpoint_path, onnx_path


def test_onnx_export(
    exported_models: tuple[Path, Path],
) -> None:
    _, onnx_path = exported_models

    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0

    onnx.checker.check_model(str(onnx_path))


@pytest.mark.parametrize("batch_size", [1, 3, 8, 32])
def test_prediction_parity(
    exported_models: tuple[Path, Path],
    batch_size: int,
) -> None:
    checkpoint_path, onnx_path = exported_models

    pytorch_predictor = DockingPredictor(checkpoint_path)
    onnx_predictor = ONNXDockingPredictor(onnx_path)

    molecules = ["CCO", "CC(=O)O", "c1ccccc1", "CCN"]
    smiles = [molecules[i % len(molecules)] for i in range(batch_size)]

    expected = pytorch_predictor.predict_many(smiles)
    actual = onnx_predictor.predict_many(smiles)

    assert actual.shape == (batch_size,)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-5,
        rtol=0,
    )


def test_single_prediction(
    exported_models: tuple[Path, Path],
) -> None:
    _, onnx_path = exported_models

    predictor = ONNXDockingPredictor(onnx_path)

    single = predictor.predict_one("CCO")
    batch = predictor.predict_many(["CCO"])[0]

    assert single == pytest.approx(batch, abs=1e-5)


@pytest.mark.parametrize("smiles", ["", "invalid_smiles"])
def test_invalid_smiles(
    exported_models: tuple[Path, Path],
    smiles: str,
) -> None:
    _, onnx_path = exported_models
    predictor = ONNXDockingPredictor(onnx_path)

    with pytest.raises(ValueError):
        predictor.predict_one(smiles)


def test_empty_batch(
    exported_models: tuple[Path, Path],
) -> None:
    _, onnx_path = exported_models
    predictor = ONNXDockingPredictor(onnx_path)

    with pytest.raises(ValueError):
        predictor.predict_many([])


@pytest.mark.parametrize(
    "shape",
    [(N_FEATURES,), (2, N_FEATURES - 1), (0, N_FEATURES)],
)
def test_invalid_feature_shape(
    exported_models: tuple[Path, Path],
    shape: tuple[int, ...],
) -> None:
    _, onnx_path = exported_models
    predictor = ONNXDockingPredictor(onnx_path)

    with pytest.raises(ValueError):
        predictor.predict_features(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_features(
    exported_models: tuple[Path, Path],
    value: float,
) -> None:
    _, onnx_path = exported_models
    predictor = ONNXDockingPredictor(onnx_path)

    features = np.zeros((1, N_FEATURES), dtype=np.float32)
    features[0, 0] = value

    with pytest.raises(ValueError):
        predictor.predict_features(features)
