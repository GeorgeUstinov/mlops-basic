import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

URL = os.getenv(
    "CHECK_URL",
    "http://docking-serve",
)


def request(
    path: str,
    smiles: list[str] | None = None,
    key: str | None = None,
) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}

    if key is not None:
        headers["X-API-Key"] = key

    data = json.dumps({"smiles": smiles}).encode() if smiles is not None else None

    req = urllib.request.Request(
        URL + path,
        data=data,
        headers=headers,
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, json.load(response)

    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def main() -> None:
    key = Path("/run/docking-secrets/api-key").read_text().strip()

    health, health_body = request("/health")

    without_key, _ = request("/predict", ["CCO"])

    with_key, prediction = request("/predict", ["CCO"], key)

    two_molecules, _ = request("/predict", ["CCO", "CCN"], key)

    model_hash = hashlib.sha256(Path("/models/model.onnx").read_bytes()).hexdigest()

    result = {
        "health": health,
        "version": health_body["version"],
        "without_key": without_key,
        "with_key": with_key,
        "two_molecules": two_molecules,
        "predictions": prediction.get("predictions"),
        "model_sha256": model_hash,
    }

    print(json.dumps(result, indent=2))

    assert health == 200
    assert without_key == 401
    assert with_key == 200
    assert two_molecules == int(sys.argv[1])
    assert health_body["version"] == sys.argv[2]


if __name__ == "__main__":
    main()
