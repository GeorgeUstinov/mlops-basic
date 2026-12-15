"""Filter chemical solutions by solute mass."""

import argparse
from pathlib import Path

from mlops_basic.chem_pipeline.csv_io import read_csv, write_csv
from mlops_basic.chem_pipeline.generate import FIELDNAMES

INPUT_PATH = Path("data/raw/solutions.csv")
OUTPUT_PATH = Path("data/processed/filtered.csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter solutions by minimum solute mass."
    )
    parser.add_argument("--min-mass-g", type=float, required=True)
    args = parser.parse_args()

    rows = read_csv(INPUT_PATH)

    filtered = [row for row in rows if float(row["solute_mass_g"]) >= args.min_mass_g]

    write_csv(OUTPUT_PATH, filtered, FIELDNAMES)

    print(f"Filtered solutions: {len(filtered)}/{len(rows)}")


if __name__ == "__main__":
    main()
