import pytest

from mlops_basic.mass_fraction import mass_fraction


@pytest.mark.parametrize(
    ("solute_mass", "solution_mass", "expected"),
    [
        (20.0, 100.0, 0.2),
        (15.0, 60.0, 0.25),
        (5.0, 200.0, 0.025),
        (0.0, 100.0, 0.0),
        (100.0, 100.0, 1.0),
    ],
)
def test_mass_fraction_valid(
    solute_mass: float,
    solution_mass: float,
    expected: float,
) -> None:
    assert mass_fraction(solute_mass, solution_mass) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("solute_mass", "solution_mass"),
    [
        (-5.0, 100.0),
        (20.0, 0.0),
        (20.0, -100.0),
        (120.0, 100.0),
        (float("nan"), 100.0),
        (20.0, float("nan")),
        (float("inf"), 100.0),
        (20.0, float("inf")),
    ],
)
def test_mass_fraction_invalid(
    solute_mass: float,
    solution_mass: float,
) -> None:
    with pytest.raises(ValueError):
        mass_fraction(solute_mass, solution_mass)
