#!/usr/bin/env bash
set -euo pipefail

CONTEXT=kind-docking-mlops
RELEASE=docking-serve
CHART=helm/docking-serve
REPORT=docs/helm

NS="docking-helm-$(python3 -c 'import uuid; print(uuid.uuid4().hex[:8])')"

mkdir -p "$REPORT"

k() {
    kubectl --context "$CONTEXT" -n "$NS" "$@"
}

h() {
    helm --kube-context "$CONTEXT" -n "$NS" "$@"
}

cleanup() {
    kubectl --context "$CONTEXT" delete namespace "$NS" \
        --ignore-not-found --timeout=240s
}

inspect() {
    k rollout status deployment/"$RELEASE" --timeout=240s >&2

    k exec -i deployment/"$RELEASE" -c serve -- \
        env CHECK_URL=http://127.0.0.1:8000 \
        python - "$1" "$2" \
        < k8s/hw11/check_service.py
}

check_replicas() {
    local actual
    actual=$(k get deployment "$RELEASE" \
        -o jsonpath='{.status.readyReplicas}')

    test "$actual" = "$1"
}

# Static checks
helm lint "$CHART"
helm lint "$CHART" -f "$CHART/test-values.yaml"

helm template "$RELEASE" "$CHART" > /dev/null
helm template "$RELEASE" "$CHART" \
    -f "$CHART/test-values.yaml" > /dev/null

# Isolated namespace
kubectl --context "$CONTEXT" create namespace "$NS"
trap cleanup EXIT

# Create Secret without exposing its value
python3 - "$NS" <<'PY' | k create -f -
import json
import secrets
import sys

print(json.dumps({
    "apiVersion": "v1",
    "kind": "Secret",
    "metadata": {
        "name": "docking-secret",
        "namespace": sys.argv[1],
    },
    "type": "Opaque",
    "stringData": {
        "api-key": secrets.token_hex(24),
    },
}))
PY

# Install
h install "$RELEASE" "$CHART" \
    --wait --timeout 5m

check_replicas 2

inspect 200 helm-v1 | tee "$REPORT/install.json"

k get pvc "$RELEASE-model" \
    -o jsonpath='{.spec.volumeName}' \
    > "$REPORT/pv_before.txt"

# Upgrade
h upgrade "$RELEASE" "$CHART" \
    -f "$CHART/test-values.yaml" \
    --wait --timeout 5m

check_replicas 1

inspect 422 helm-test | tee "$REPORT/upgrade.json"

# Rollback
h rollback "$RELEASE" 1 \
    --wait --timeout 5m

check_replicas 2

inspect 200 helm-v1 | tee "$REPORT/rollback.json"

k get pvc "$RELEASE-model" \
    -o jsonpath='{.spec.volumeName}' \
    > "$REPORT/pv_after.txt"

h history "$RELEASE" -o json \
    > "$REPORT/history.json"

# Compare results
python3 - <<'PY'
import json
import math
from pathlib import Path

folder = Path("docs/helm")

reports = [
    json.loads((folder / f"{name}.json").read_text())
    for name in ("install", "upgrade", "rollback")
]

assert len({r["model_sha256"] for r in reports}) == 1

assert (
    (folder / "pv_before.txt").read_text()
    == (folder / "pv_after.txt").read_text()
)

assert all(
    math.isclose(
        r["predictions"][0],
        reports[0]["predictions"][0],
        abs_tol=1e-6,
    )
    for r in reports
)

history = json.loads((folder / "history.json").read_text())

assert [int(r["revision"]) for r in history] == [1, 2, 3]
assert history[-1]["status"] == "deployed"

print("Install: PASSED")
print("Upgrade: PASSED")
print("Rollback: PASSED")
print("Model persistence: PASSED")
print("Release history: PASSED")
PY

h uninstall "$RELEASE" --wait --timeout 5m

cleanup
trap - EXIT

echo "All Helm checks passed!"