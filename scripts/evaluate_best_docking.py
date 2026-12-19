import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np

from mlops_basic.docking.data import load_dataset, prepare_data
from mlops_basic.docking.inference import DockingPredictor
from mlops_basic.docking.train import evaluate

mlflow.set_tracking_uri("http://127.0.0.1:5000")

output_dir = Path("artifacts/docking/experiments")
data_path = Path("data/docking/molecules.csv")

summary = json.loads((output_dir / "summary.json").read_text())

best_run = summary["best_run"]
run_id = best_run["run_id"]

data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()

if data_hash != summary["dataset_sha256"]:
    raise ValueError("Dataset hash mismatch")

dataset = load_dataset(data_path)
data = prepare_data(dataset, seed=42)

with TemporaryDirectory() as temporary_dir:
    model_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="training/model.pt",
        dst_path=temporary_dir,
    )

    predictor = DockingPredictor(Path(model_path))

    predictions = predictor.predict_many(data.test.smiles)

metrics = evaluate(data.test.targets, predictions)

baseline = evaluate(
    data.test.targets,
    np.full_like(data.test.targets, data.train.targets.mean()),
)

report = {
    "run_id": run_id,
    "configuration": best_run["name"],
    "test": metrics,
    "baseline_test": baseline,
}

with mlflow.start_run(run_id=run_id):
    mlflow.log_metrics(
        {
            "test_mae": metrics["mae"],
            "test_rmse": metrics["rmse"],
            "test_r2": metrics["r2"],
        }
    )

    mlflow.set_tags(
        {
            "selected": "true",
            "selection_metric": "val_rmse",
        }
    )

    mlflow.log_dict(report, "evaluation/test_metrics.json")

(output_dir / "best_test_metrics.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("Selected model:", best_run["name"])
print(json.dumps(report, indent=2))
