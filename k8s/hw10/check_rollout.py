import json
import math
import sys
import time
import urllib.request
from collections import Counter

URL = "http://docking-serve/predict"
N_REQUESTS = 150


def main() -> None:
    versions: Counter[str] = Counter()
    errors: list[str] = []

    for index in range(N_REQUESTS):
        try:
            request = urllib.request.Request(
                URL,
                data=json.dumps({"smiles": ["CCO"]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            with urllib.request.urlopen(request, timeout=5) as response:
                result = json.load(response)

            if result["count"] != 1:
                raise ValueError("Invalid prediction count")

            if not math.isfinite(result["predictions"][0]):
                raise ValueError("Invalid prediction")

            versions[result["model_version"]] += 1

        except Exception as exc:
            errors.append(f"Request {index}: {exc}")

        time.sleep(0.35)

    summary = {
        "total_requests": N_REQUESTS,
        "successful_requests": sum(versions.values()),
        "failed_requests": len(errors),
        "versions": dict(versions),
        "errors": errors,
        "parity_passed": (not errors and {"v1", "v2"}.issubset(versions)),
    }

    print(json.dumps(summary, indent=2))

    if not summary["parity_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
