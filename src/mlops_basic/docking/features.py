import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import (
    QED,
    Crippen,
    Descriptors,
    rdFingerprintGenerator,
    rdMolDescriptors,
)

FP_SIZE = 2048
FP_RADIUS = 2

DESCRIPTOR_NAMES = (
    "MolWt",
    "LogP",
    "TPSA",
    "HBD",
    "HBA",
    "RotatableBonds",
    "RingCount",
    "AromaticRings",
    "HeavyAtomCount",
    "FractionCSP3",
    "FormalCharge",
    "QED",
)

N_FEATURES = FP_SIZE + len(DESCRIPTOR_NAMES)

MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=FP_RADIUS,
    fpSize=FP_SIZE,
    includeChirality=True,
)


def parse_smiles(smiles: str) -> Chem.Mol:
    """Parse a SMILES string and validate the molecule."""
    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    return molecule


def canonicalize_smiles(smiles: str) -> str:
    """Return canonical isomeric SMILES."""
    molecule = parse_smiles(smiles)
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def morgan_fingerprint(molecule: Chem.Mol) -> NDArray[np.float32]:
    """Calculate a binary Morgan fingerprint."""
    return np.asarray(
        MORGAN_GENERATOR.GetFingerprintAsNumPy(molecule),
        dtype=np.float32,
    )


def molecular_descriptors(molecule: Chem.Mol) -> NDArray[np.float32]:
    """Calculate physicochemical molecular descriptors."""
    return np.asarray(
        [
            Descriptors.MolWt(molecule),  # ty: ignore[missing-attribute]
            Crippen.MolLogP(molecule),  # ty: ignore[missing-attribute]
            rdMolDescriptors.CalcTPSA(molecule),
            rdMolDescriptors.CalcNumHBD(molecule),
            rdMolDescriptors.CalcNumHBA(molecule),
            rdMolDescriptors.CalcNumRotatableBonds(molecule),
            rdMolDescriptors.CalcNumRings(molecule),
            rdMolDescriptors.CalcNumAromaticRings(molecule),
            molecule.GetNumHeavyAtoms(),
            rdMolDescriptors.CalcFractionCSP3(molecule),
            Chem.GetFormalCharge(molecule),
            QED.qed(molecule),
        ],
        dtype=np.float32,
    )


def featurize(smiles: str) -> NDArray[np.float32]:
    """Combine fingerprints and descriptors into one feature vector."""
    molecule = parse_smiles(smiles)

    features = np.concatenate(
        [
            morgan_fingerprint(molecule),
            molecular_descriptors(molecule),
        ]
    )

    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite features for SMILES: {smiles!r}")

    return features
