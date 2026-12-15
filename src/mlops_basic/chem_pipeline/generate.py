"""Generate a deterministic dataset of chemical solutions."""

import csv
from pathlib import Path

OUTPUT_PATH = Path("data/raw/solutions.csv")

FIELDNAMES = [
    "solution_id",
    "solute",
    "solute_mass_g",
    "molar_mass_g_mol",
    "solvent_mass_g",
]

SOLUTIONS = [
    ("S01", "NaCl", 5.844, 58.44, 100.0),
    ("S02", "NaCl", 11.688, 58.44, 200.0),
    ("S03", "NaCl", 29.22, 58.44, 250.0),
    ("S04", "KCl", 7.455, 74.55, 100.0),
    ("S05", "KCl", 14.91, 74.55, 400.0),
    ("S06", "KCl", 37.275, 74.55, 500.0),
    ("S07", "Glucose", 9.008, 180.16, 100.0),
    ("S08", "Glucose", 18.016, 180.16, 200.0),
    ("S09", "Glucose", 45.04, 180.16, 250.0),
    ("S10", "Urea", 3.003, 60.06, 100.0),
    ("S11", "Urea", 12.012, 60.06, 200.0),
    ("S12", "Urea", 30.03, 60.06, 250.0),
]


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDNAMES)
        writer.writerows(SOLUTIONS)

    print(f"Generated {len(SOLUTIONS)} rows: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
