"""Calculate mass fraction and molality for filtered solutions."""

from pathlib import Path

from mlops_basic.chem_pipeline.csv_io import read_csv, write_csv
from mlops_basic.chem_pipeline.generate import FIELDNAMES
from mlops_basic.mass_fraction import mass_fraction
from mlops_basic.molality import molality

INPUT_PATH = Path("data/processed/filtered.csv")
OUTPUT_PATH = Path("data/processed/calculated.csv")

OUTPUT_FIELDS = [
    *FIELDNAMES,
    "solution_mass_g",
    "mass_fraction",
    "molality_mol_kg",
]


def main() -> None:
    rows = read_csv(INPUT_PATH)
    results: list[dict[str, str]] = []

    for row in rows:
        solute_mass = float(row["solute_mass_g"])
        molar_mass = float(row["molar_mass_g_mol"])
        solvent_mass = float(row["solvent_mass_g"])

        solution_mass = solute_mass + solvent_mass

        fraction = mass_fraction(solute_mass, solution_mass)
        concentration = molality(
            solute_mass,
            molar_mass,
            solvent_mass,
        )

        results.append(
            {
                **row,
                "solution_mass_g": str(solution_mass),
                "mass_fraction": str(fraction),
                "molality_mol_kg": str(concentration),
            }
        )

    write_csv(OUTPUT_PATH, results, OUTPUT_FIELDS)

    print(f"Calculated properties for {len(results)} solutions.")


if __name__ == "__main__":
    main()
