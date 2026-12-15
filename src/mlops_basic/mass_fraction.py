"""Расчёт массовой доли растворённого вещества."""

import argparse
import math


def mass_fraction(solute_mass: float, solution_mass: float) -> float:
    """Рассчитать массовую долю вещества по массам в граммах."""

    if not math.isfinite(solute_mass) or not math.isfinite(solution_mass):
        raise ValueError("Массы должны быть конечными числами.")

    if solute_mass < 0:
        raise ValueError("Масса вещества не может быть отрицательной.")

    if solution_mass <= 0:
        raise ValueError("Масса раствора должна быть положительной.")

    if solute_mass > solution_mass:
        raise ValueError("Масса вещества превышает массу раствора.")

    return solute_mass / solution_mass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Расчёт массовой доли растворённого вещества."
    )
    parser.add_argument(
        "solute_mass",
        type=float,
        help="Масса вещества, г",
    )
    parser.add_argument(
        "solution_mass",
        type=float,
        help="Масса раствора, г",
    )

    args = parser.parse_args()

    try:
        fraction = mass_fraction(args.solute_mass, args.solution_mass)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Mass fraction: {fraction:.6g}")
    print(f"Mass percentage: {fraction * 100:.6g}%")


if __name__ == "__main__":
    main()
