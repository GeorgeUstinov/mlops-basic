"""Calculate summary metrics for the processed dataset."""

import argparse
import json
from pathlib import Path
from statistics import mean

from mlops_basic.chem_pipeline.csv_io import read_csv

INPUT_PATH = Path("data/processed/calculated.csv")
OUTPUT_PATH = Path("metrics/chemistry.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize chemical solution properties."
    )
    parser.add_argument(
        "--decimal-places",
        type=int,
        required=True,
    )
    args = parser.parse_args()

    rows = read_csv(INPUT_PATH)

    fractions = [float(row["mass_fraction"]) for row in rows]

    molalities = [float(row["molality_mol_kg"]) for row in rows]

    digits = args.decimal_places

    metrics = {
        "n_solutions": len(rows),
        "mean_mass_fraction": round(mean(fractions), digits) if fractions else None,
        "mean_molality": round(mean(molalities), digits) if molalities else None,
        "max_molality": round(max(molalities), digits) if molalities else None,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
