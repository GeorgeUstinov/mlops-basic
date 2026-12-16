import json
import sys
from importlib import import_module
from pathlib import Path

import pytest


def run_stage(
    module: str,
    arguments: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", [module, *arguments])

    stage = import_module(f"mlops_basic.chem_pipeline.{module}")
    getattr(stage, "main")()


@pytest.mark.parametrize(
    ("min_mass", "expected_count", "expected_fraction", "expected_molality"),
    [
        (10.0, 8, 0.083, 1.125),
        (25.0, 4, 0.1085, 1.5),
    ],
)
def test_chem_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    min_mass: float,
    expected_count: int,
    expected_fraction: float,
    expected_molality: float,
) -> None:
    monkeypatch.chdir(tmp_path)

    Path("data/raw").mkdir(parents=True)
    Path("data/processed").mkdir(parents=True)
    Path("metrics").mkdir()

    run_stage("generate", [], monkeypatch)

    assert Path("data/raw/solutions.csv").is_file()

    run_stage(
        "filter",
        ["--min-mass-g", str(min_mass)],
        monkeypatch,
    )

    assert Path("data/processed/filtered.csv").is_file()

    run_stage("calculate", [], monkeypatch)

    assert Path("data/processed/calculated.csv").is_file()

    run_stage(
        "summarize",
        ["--decimal-places", "4"],
        monkeypatch,
    )

    metrics_path = Path("metrics/chemistry.json")
    assert metrics_path.is_file()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert metrics["n_solutions"] == expected_count

    assert metrics["mean_mass_fraction"] == pytest.approx(expected_fraction)

    assert metrics["mean_molality"] == pytest.approx(expected_molality)

    assert metrics["max_molality"] == pytest.approx(2.0)
