#!/usr/bin/env bash
set -euo pipefail

export AIRFLOW_UID="$(id -u)"

PROJECT="docking-airflow-test-$(date +%s)-$$"

mkdir -p artifacts/docking/airflow
mkdir -p docs/airflow

compose() {
    docker compose \
        -p "$PROJECT" \
        -f airflow/compose.yaml "$@"
}

cleanup() {
    compose down -v --remove-orphans
}

trap cleanup EXIT

compose config --quiet

compose run --rm --no-deps airflow bash -ec '
    airflow version
    airflow db migrate
    python -u /opt/airflow/dags/docking_etl.py
'

cp artifacts/docking/airflow/check.json \
    docs/airflow/check.json

cleanup
trap - EXIT

echo "Airflow integration test completed successfully!"