import numpy as np
import pytest

from mlops_basic.docking.features import (
    FP_SIZE,
    N_FEATURES,
    canonicalize_smiles,
    featurize,
)


@pytest.mark.parametrize(
    "smiles",
    ["CCO", "c1ccccc1", "CC(=O)O", "C[C@H](O)Cl"],
)
def test_feature_shape(smiles: str) -> None:
    features = featurize(smiles)

    assert features.shape == (N_FEATURES,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_binary_fingerprint() -> None:
    fingerprint = featurize("CCO")[:FP_SIZE]

    assert np.isin(fingerprint, [0, 1]).all()
    assert fingerprint.sum() > 0


def test_ethanol_descriptors() -> None:
    descriptors = featurize("CCO")[FP_SIZE:]

    assert descriptors[0] == pytest.approx(46.069, abs=0.01)
    assert descriptors[2] == pytest.approx(20.23, abs=0.01)
    assert descriptors[3] == 1
    assert descriptors[4] == 1
    assert descriptors[8] == 3


def test_equivalent_smiles() -> None:
    np.testing.assert_allclose(
        featurize("CCO"),
        featurize("OCC"),
    )


def test_deterministic_features() -> None:
    np.testing.assert_array_equal(
        featurize("CCO"),
        featurize("CCO"),
    )


def test_canonicalization() -> None:
    assert canonicalize_smiles("OCC") == canonicalize_smiles("CCO")


@pytest.mark.parametrize("smiles", ["", "invalid", "C1CC"])
def test_invalid_smiles(smiles: str) -> None:
    with pytest.raises(ValueError):
        featurize(smiles)
