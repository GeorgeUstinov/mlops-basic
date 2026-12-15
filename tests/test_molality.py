import pytest

from mlops_basic.molality import molality


@pytest.mark.parametrize(
    ("solute_mass", "molar_mass", "solvent_mass", "expected"),
    [
        (58.44, 58.44, 1000.0, 1.0),
        (58.44, 58.44, 500.0, 2.0),
        (18.0, 18.0, 2000.0, 0.5),
        (10.0, 50.0, 100.0, 2.0),
        (0.0, 58.44, 1000.0, 0.0),
    ],
)
def test_molality_valid(
    solute_mass: float,
    molar_mass: float,
    solvent_mass: float,
    expected: float,
) -> None:
    assert molality(solute_mass, molar_mass, solvent_mass) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("solute_mass", "molar_mass", "solvent_mass"),
    [
        (-10.0, 50.0, 100.0),
        (10.0, 0.0, 100.0),
        (10.0, -50.0, 100.0),
        (10.0, 50.0, 0.0),
        (10.0, 50.0, -100.0),
        (float("nan"), 50.0, 100.0),
        (10.0, float("nan"), 100.0),
        (10.0, 50.0, float("nan")),
        (float("inf"), 50.0, 100.0),
        (10.0, float("inf"), 100.0),
        (10.0, 50.0, float("inf")),
    ],
)
def test_molality_invalid(
    solute_mass: float,
    molar_mass: float,
    solvent_mass: float,
) -> None:
    with pytest.raises(ValueError):
        molality(solute_mass, molar_mass, solvent_mass)
