import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import torch
from mlflow import MlflowClient

from mlops_basic.docking.data import load_dataset, prepare_data
from mlops_basic.docking.features import featurize
from mlops_basic.docking.inference import DockingPredictor
from mlops_basic.docking.onnx_export import export_checkpoint
from mlops_basic.docking.onnx_inference import ONNXDockingPredictor

mlflow.set_tracking_uri("http://127.0.0.1:5000")

torch.set_num_threads(2)

client = MlflowClient()

runs = {
    "baseline": "2cf222c4123b48d2844765561e6b16bc",
    "small_mlp": "76b9bdb9425544c9acc119578ec1326a",
}

root = Path("artifacts/docking/onnx")

dataset = load_dataset(Path("data/docking/molecules.csv"))

data = prepare_data(dataset, seed=42)

smiles = data.validation.smiles

features = np.stack([featurize(value) for value in smiles])

reports = []

for name, run_id in runs.items():
    print(f"\nExporting model: {name}")

    output_dir = root / name
    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as temporary_dir:
        checkpoint = Path(
            mlflow.artifacts.download_artifacts(
                run_id=run_id,
                artifact_path="training/model.pt",
                dst_path=temporary_dir,
            )
        )

        pytorch_predictor = DockingPredictor(checkpoint)

        expected = pytorch_predictor.predict_many(smiles)

        onnx_path = output_dir / "model.onnx"

        export_checkpoint(
            checkpoint,
            onnx_path,
        )

    onnx_predictor = ONNXDockingPredictor(onnx_path)

    # Check different batch sizes
    batch_results = {}

    for batch_size in (1, 8, 64, len(smiles)):
        actual = onnx_predictor.predict_features(features[:batch_size])

        difference = float(np.max(np.abs(actual - expected[:batch_size])))

        np.testing.assert_allclose(
            actual,
            expected[:batch_size],
            rtol=0,
            atol=1e-5,
        )

        batch_results[str(batch_size)] = difference

        print(f"Batch {batch_size}: max difference = {difference:.8e}")

    run = client.get_run(run_id)

    report = {
        "name": name,
        "run_id": run_id,
        "validation_rmse": run.data.metrics["val_rmse"],
        "onnx_size_bytes": onnx_path.stat().st_size,
        "molecules_checked": len(smiles),
        "batch_differences": batch_results,
        "max_absolute_difference": max(batch_results.values()),
        "parity_passed": True,
    }

    (output_dir / "parity.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    reports.append(report)

(root / "summary.json").write_text(
    json.dumps(reports, indent=2),
    encoding="utf-8",
)

print("\nExport summary:")
print(json.dumps(reports, indent=2))
