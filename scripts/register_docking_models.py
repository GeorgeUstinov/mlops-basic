import hashlib
import json
from pathlib import Path

import mlflow
import mlflow.onnx
import numpy as np
import onnx
import onnxruntime
from mlflow import MlflowClient
from mlflow.models import infer_signature

from mlops_basic.docking.features import featurize
from mlops_basic.docking.onnx_inference import ONNXDockingPredictor

MODEL_NAME = "docking-score-onnx"

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

root = Path("artifacts/docking/onnx")

reports = json.loads((root / "summary.json").read_text())

registered = []

for report in reports:
    name = report["name"]
    run_id = report["run_id"]

    if not report["parity_passed"]:
        raise ValueError(f"Parity check failed: {name}")

    model_path = root / name / "model.onnx"

    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    existing = next(
        (
            version
            for version in client.search_model_versions(f"name = '{MODEL_NAME}'")
            if version.tags.get("source_run_id") == run_id
            and version.tags.get("onnx_sha256") == model_hash
        ),
        None,
    )

    if existing is not None:
        version = existing

        print(f"Model {name} already registered: version {version.version}")

    else:
        onnx_model = onnx.load(str(model_path))

        predictor = ONNXDockingPredictor(model_path)

        sample_input = np.stack([featurize("CCO"), featurize("c1ccccc1")])

        sample_output = predictor.predict_features(sample_input)

        signature = infer_signature(
            sample_input,
            sample_output,
        )

        with mlflow.start_run(run_id=run_id):
            model_info = mlflow.onnx.log_model(
                onnx_model=onnx_model,
                name="onnx_model",
                signature=signature,
                input_example=sample_input,
                save_as_external_data=False,
                pip_requirements=[
                    f"onnx=={onnx.__version__}",
                    f"onnxruntime=={onnxruntime.__version__}",
                    f"numpy=={np.__version__}",
                ],
            )

            mlflow.log_metrics(
                {
                    "onnx_size_bytes": report["onnx_size_bytes"],
                    "onnx_max_difference": report["max_absolute_difference"],
                }
            )

        version = mlflow.register_model(
            model_info.model_uri,
            MODEL_NAME,
        )

        tags = {
            "configuration": name,
            "source_run_id": run_id,
            "onnx_sha256": model_hash,
            "validation_rmse": str(report["validation_rmse"]),
            "parity_passed": "true",
        }

        for key, value in tags.items():
            client.set_model_version_tag(
                MODEL_NAME,
                version.version,
                key,
                value,
            )

    registered.append(
        {
            "configuration": name,
            "version": version.version,
            "source_run_id": run_id,
            "validation_rmse": report["validation_rmse"],
        }
    )

# Select champion by validation RMSE
registered.sort(key=lambda item: item["validation_rmse"])

champion = registered[0]
candidate = registered[1]

client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    champion["version"],
)

client.set_registered_model_alias(
    MODEL_NAME,
    "candidate",
    candidate["version"],
)

result = {
    "model_name": MODEL_NAME,
    "versions": registered,
    "champion": champion,
    "candidate": candidate,
}

(root / "registry_summary.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)

print("\nModel Registry summary:")
print(json.dumps(result, indent=2))
