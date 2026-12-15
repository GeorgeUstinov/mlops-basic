"""Расчёт моляльной концентрации раствора."""

import argparse
import math


def molality(
    solute_mass: float,
    molar_mass: float,
    solvent_mass: float,
) -> float:
    """Рассчитать моляльность в моль/кг.

    Массы выражаются в граммах,
    молярная масса — в г/моль.
    """

    if not all(
        math.isfinite(value) for value in (solute_mass, molar_mass, solvent_mass)
    ):
        raise ValueError("Все параметры должны быть конечными числами.")

    if solute_mass < 0:
        raise ValueError("Масса вещества не может быть отрицательной.")

    if molar_mass <= 0:
        raise ValueError("Молярная масса должна быть положительной.")

    if solvent_mass <= 0:
        raise ValueError("Масса растворителя должна быть положительной.")

    amount = solute_mass / molar_mass
    solvent_mass_kg = solvent_mass / 1000

    return amount / solvent_mass_kg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Расчёт моляльной концентрации раствора."
    )
    parser.add_argument("solute_mass", type=float, help="Масса вещества, г")
    parser.add_argument("molar_mass", type=float, help="Молярная масса, г/моль")
    parser.add_argument("solvent_mass", type=float, help="Масса растворителя, г")

    args = parser.parse_args()

    try:
        result = molality(
            args.solute_mass,
            args.molar_mass,
            args.solvent_mass,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Molality: {result:.6g} mol/kg")


if __name__ == "__main__":
    main()
