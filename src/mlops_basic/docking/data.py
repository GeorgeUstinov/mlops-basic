import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mlops_basic.docking.features import (
    FP_SIZE,
    canonicalize_smiles,
    featurize,
)

FloatArray = NDArray[np.float32]


@dataclass
class Dataset:
    smiles: list[str]
    features: FloatArray
    targets: FloatArray

    def __len__(self) -> int:
        return len(self.smiles)


@dataclass
class PreparedData:
    train: Dataset
    validation: Dataset
    test: Dataset
    descriptor_mean: FloatArray
    descriptor_scale: FloatArray


def load_dataset(path: Path) -> Dataset:
    """Load molecules and aggregate canonical duplicates."""
    grouped: dict[str, list[float]] = {}

    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            smiles = canonicalize_smiles(row["smiles"])
            score = float(row["docking_score"])

            if not math.isfinite(score):
                raise ValueError(f"Invalid docking score: {score}")

            grouped.setdefault(smiles, []).append(score)

    if not grouped:
        raise ValueError("Dataset is empty")

    smiles_list = sorted(grouped)

    features = np.stack([featurize(smiles) for smiles in smiles_list])

    targets = np.asarray(
        [np.mean(grouped[smiles]) for smiles in smiles_list],
        dtype=np.float32,
    )

    return Dataset(
        smiles=smiles_list,
        features=features,
        targets=targets,
    )


def standardize_features(
    features: FloatArray,
    mean: FloatArray,
    scale: FloatArray,
) -> FloatArray:
    """Standardize descriptors while preserving binary fingerprints."""
    result = features.copy()

    result[:, FP_SIZE:] = (result[:, FP_SIZE:] - mean) / scale

    return result


def prepare_data(
    dataset: Dataset,
    seed: int = 42,
) -> PreparedData:
    """Create reproducible train, validation and test subsets."""
    n = len(dataset)

    if n < 7:
        raise ValueError("At least 7 molecules are required")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)

    n_train = int(n * 0.70)
    n_validation = int(n * 0.15)

    train_indices = indices[:n_train]
    validation_indices = indices[n_train : n_train + n_validation]
    test_indices = indices[n_train + n_validation :]

    train_descriptors = dataset.features[train_indices, FP_SIZE:]

    mean = train_descriptors.mean(axis=0, dtype=np.float64).astype(np.float32)

    scale = train_descriptors.std(axis=0, dtype=np.float64).astype(np.float32)

    scale = np.where(scale > 1e-6, scale, 1.0).astype(np.float32)

    def subset(selected: NDArray[np.int64]) -> Dataset:
        return Dataset(
            smiles=[dataset.smiles[int(i)] for i in selected],
            features=standardize_features(
                dataset.features[selected],
                mean,
                scale,
            ),
            targets=dataset.targets[selected],
        )

    return PreparedData(
        train=subset(train_indices),
        validation=subset(validation_indices),
        test=subset(test_indices),
        descriptor_mean=mean,
        descriptor_scale=scale,
    )
