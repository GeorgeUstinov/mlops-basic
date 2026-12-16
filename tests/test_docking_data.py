from pathlib import Path

import numpy as np
import pytest

from mlops_basic.docking.data import load_dataset, prepare_data
from mlops_basic.docking.features import FP_SIZE, N_FEATURES


@pytest.fixture
def dataset_path(tmp_path: Path) -> Path:
    path = tmp_path / "molecules.csv"

    path.write_text(
        "smiles,docking_score\n"
        "CCO,-7.0\n"
        "OCC,-8.0\n"
        "CC,-7.1\n"
        "CCC,-7.2\n"
        "CCCC,-7.3\n"
        "CCCO,-7.4\n"
        "CCN,-7.5\n"
        "c1ccccc1,-7.6\n"
        "CC(=O)O,-7.7\n"
        "CCCl,-7.8\n"
        "CCBr,-7.9\n",
        encoding="utf-8",
    )

    return path


def test_load_dataset(dataset_path: Path) -> None:
    dataset = load_dataset(dataset_path)

    assert len(dataset) == 10
    assert dataset.features.shape == (10, N_FEATURES)
    assert dataset.targets.shape == (10,)


def test_duplicate_aggregation(dataset_path: Path) -> None:
    dataset = load_dataset(dataset_path)
    index = dataset.smiles.index("CCO")

    assert dataset.targets[index] == pytest.approx(-7.5)


def test_split_sizes(dataset_path: Path) -> None:
    data = prepare_data(load_dataset(dataset_path))

    assert len(data.train) == 7
    assert len(data.validation) == 1
    assert len(data.test) == 2


def test_no_data_leakage(dataset_path: Path) -> None:
    data = prepare_data(load_dataset(dataset_path))

    train = set(data.train.smiles)
    validation = set(data.validation.smiles)
    test = set(data.test.smiles)

    assert not train & validation
    assert not train & test
    assert not validation & test


def test_reproducibility(dataset_path: Path) -> None:
    dataset = load_dataset(dataset_path)

    first = prepare_data(dataset, seed=42)
    second = prepare_data(dataset, seed=42)

    assert first.train.smiles == second.train.smiles

    np.testing.assert_array_equal(
        first.train.features,
        second.train.features,
    )


def test_standardization(dataset_path: Path) -> None:
    data = prepare_data(load_dataset(dataset_path))

    fingerprints = data.train.features[:, :FP_SIZE]
    descriptors = data.train.features[:, FP_SIZE:]

    assert np.isin(fingerprints, [0, 1]).all()
    assert np.isfinite(descriptors).all()

    np.testing.assert_allclose(
        descriptors.mean(axis=0),
        0,
        atol=1e-5,
    )
