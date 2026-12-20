import csv
import hashlib
import json
import math
import shutil
import statistics
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.decorators import dag, task
from airflow.operators.python import get_current_context
from airflow.sensors.filesystem import FileSensor

INPUT = Path("/opt/airflow/input/molecules.csv")
OUTPUT = Path("/opt/airflow/output")
COLUMNS = ["smiles", "docking_score"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dag(
    dag_id="docking_etl",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(seconds=10),
    },
    tags=["mlops", "chemistry", "etl"],
)
def docking_etl():
    wait_for_file = FileSensor(
        task_id="wait_for_file",
        filepath="molecules.csv",
        fs_conn_id="fs_default",
        poke_interval=5,
        timeout=120,
        mode="poke",
    )

    @task
    def extract() -> dict:
        run_id = get_current_context()["run_id"]

        run_key = hashlib.sha256(run_id.encode()).hexdigest()[:16]

        stage = OUTPUT / ".staging" / run_key
        stage.mkdir(parents=True, exist_ok=True)

        raw = stage / "raw.csv"

        shutil.copyfile(INPUT, raw)

        with raw.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            if reader.fieldnames != COLUMNS:
                raise ValueError("Unexpected CSV columns")

            rows = sum(1 for _ in reader)

        if rows == 0:
            raise ValueError("Empty dataset")

        return {
            "path": str(raw),
            "run_key": run_key,
            "input_rows": rows,
            "input_sha256": sha256(raw),
        }

    @task
    def transform(source: dict) -> dict:
        raw = Path(source["path"])

        grouped: dict[str, list[float]] = {}
        invalid = 0

        with raw.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                smiles = (row["smiles"] or "").strip()

                try:
                    score = float(row["docking_score"])
                except (ValueError, TypeError):
                    invalid += 1
                    continue

                if not smiles or not math.isfinite(score):
                    invalid += 1
                    continue

                grouped.setdefault(smiles, []).append(score)

        if not grouped:
            raise ValueError("No valid molecules")

        rows = [
            (smiles, statistics.mean(scores))
            for smiles, scores in sorted(grouped.items())
        ]

        cleaned = raw.parent / "cleaned.csv"

        with cleaned.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            writer.writerows(rows)

        scores = [score for _, score in rows]

        duplicates = source["input_rows"] - invalid - len(rows)

        summary = {
            "input_rows": source["input_rows"],
            "output_rows": len(rows),
            "invalid_rows": invalid,
            "duplicates_removed": duplicates,
            "min_docking_score": min(scores),
            "max_docking_score": max(scores),
            "mean_docking_score": statistics.mean(scores),
            "std_docking_score": statistics.pstdev(scores),
            "input_sha256": source["input_sha256"],
            "output_sha256": sha256(cleaned),
        }

        return {
            "path": str(cleaned),
            "run_key": source["run_key"],
            "summary": summary,
        }

    @task
    def load(transformed: dict) -> dict:
        destination = OUTPUT / "published" / transformed["run_key"]
        destination.mkdir(parents=True, exist_ok=True)

        cleaned = destination / "cleaned.csv"
        summary_path = destination / "summary.json"

        temporary = destination / "cleaned.csv.tmp"

        shutil.copyfile(transformed["path"], temporary)
        temporary.replace(cleaned)

        summary_tmp = destination / "summary.json.tmp"

        summary_tmp.write_text(json.dumps(transformed["summary"], indent=2) + "\n")
        summary_tmp.replace(summary_path)

        return {
            "data_path": str(cleaned),
            "summary_path": str(summary_path),
        }

    extracted = extract()
    transformed = transform(extracted)

    wait_for_file >> extracted
    load(transformed)


pipeline = docking_etl()


if __name__ == "__main__":
    run = pipeline.test()

    states = {instance.task_id: instance.state for instance in run.get_task_instances()}

    assert run.state == "success"

    assert states == {
        "wait_for_file": "success",
        "extract": "success",
        "transform": "success",
        "load": "success",
    }

    result = run.get_task_instance("load").xcom_pull(task_ids="load")

    summary = json.loads(Path(result["summary_path"]).read_text())

    data_path = Path(result["data_path"])

    with data_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        assert reader.fieldnames == COLUMNS

        rows = list(reader)

    assert len(rows) == summary["output_rows"]

    assert len({row["smiles"] for row in rows}) == len(rows)

    assert all(math.isfinite(float(row["docking_score"])) for row in rows)

    assert summary["input_rows"] == (
        summary["output_rows"] + summary["invalid_rows"] + summary["duplicates_removed"]
    )

    assert sha256(INPUT) == summary["input_sha256"]
    assert sha256(data_path) == summary["output_sha256"]

    report = {
        "dag_id": pipeline.dag_id,
        "dag_state": run.state,
        "tasks": states,
        "summary": summary,
        "data_validation": "PASSED",
    }

    (OUTPUT / "check.json").write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))
    print("All Airflow checks passed!")
