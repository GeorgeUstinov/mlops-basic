import json
import secrets
import subprocess
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "kind-docking-mlops"


def kube(
    *args: str,
    input_text: str | None = None,
    timeout: int = 300,
) -> str:
    result = subprocess.run(
        ["kubectl", "--context", CONTEXT, *args],
        cwd=ROOT,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return result.stdout.strip()


def main() -> None:
    namespace = f"docking-hw12-{uuid.uuid4().hex[:8]}"

    def k(
        *args: str,
        input_text: str | None = None,
    ) -> str:
        return kube(
            "-n",
            namespace,
            *args,
            input_text=input_text,
        )

    def rollout() -> None:
        print(
            k(
                "rollout",
                "status",
                "deployment/docking-serve",
                "--timeout=240s",
            )
        )

    def inspect(
        expected_status: int,
        expected_version: str,
    ) -> dict:
        code = (ROOT / "k8s/hw11/check_service.py").read_text(encoding="utf-8")

        output = k(
            "exec",
            "-i",
            "deployment/docking-serve",
            "-c",
            "serve",
            "--",
            "env",
            "CHECK_URL=http://127.0.0.1:8000",
            "python",
            "-",
            str(expected_status),
            expected_version,
            input_text=code,
        )

        return json.loads(output)

    def get_pvc() -> dict:
        return json.loads(
            k(
                "get",
                "pvc",
                "docking-model",
                "-o",
                "json",
            )
        )

    def wait_for_quota() -> str:
        deadline = time.monotonic() + 90

        while time.monotonic() < deadline:
            events = json.loads(
                k(
                    "get",
                    "events",
                    "--field-selector",
                    "reason=FailedCreate",
                    "-o",
                    "json",
                )
            )

            for event in events["items"]:
                message = event.get("message", "")

                if "exceeded quota" in message:
                    return message

            time.sleep(2)

        raise RuntimeError("Quota rejection was not detected")

    kube("get", "nodes")
    kube("create", "namespace", namespace)

    print(f"Created namespace: {namespace}")

    try:
        # Создание Secret без сохранения ключа в Git
        secret = {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {
                "name": "docking-secret",
                "namespace": namespace,
            },
            "type": "Opaque",
            "stringData": {
                "api-key": secrets.token_hex(24),
            },
        }

        k(
            "create",
            "-f",
            "-",
            input_text=json.dumps(secret),
        )

        # Переиспользование конфигурации ДЗ №11
        manifest = kube("kustomize", "k8s/hw11")

        manifest = manifest.replace(
            "namespace: docking-config",
            f"namespace: {namespace}",
        )

        k("apply", "-f", "-", input_text=manifest)
        rollout()

        # Проверка исходной конфигурации
        initial = inspect(200, "pvc-v1")
        print("Initial configuration: PASSED")

        pvc_before = get_pvc()

        # Изменение ConfigMap
        patch = {
            "data": {
                "MAX_BATCH": "1",
                "MODEL_VERSION": "hw12-limited",
            }
        }

        k(
            "patch",
            "configmap",
            "docking-settings",
            "--type=merge",
            "-p",
            json.dumps(patch),
        )

        k("rollout", "restart", "deployment/docking-serve")
        rollout()

        changed = inspect(422, "hw12-limited")
        print("ConfigMap update: PASSED")

        # Проверка сохранности модели
        k("delete", "pods", "-l", "app=docking-serve")
        rollout()

        recreated = inspect(422, "hw12-limited")
        pvc_after = get_pvc()

        assert pvc_after["status"]["phase"] == "Bound"

        assert pvc_before["spec"]["volumeName"] == pvc_after["spec"]["volumeName"]

        assert (
            initial["model_sha256"]
            == changed["model_sha256"]
            == recreated["model_sha256"]
        )

        assert initial["predictions"] == recreated["predictions"]

        print("Persistent storage: PASSED")

        # Проверка ResourceQuota
        k(
            "scale",
            "deployment/docking-serve",
            "--replicas=5",
        )

        quota_message = wait_for_quota()

        k(
            "scale",
            "deployment/docking-serve",
            "--replicas=4",
        )

        rollout()

        deployment = json.loads(
            k(
                "get",
                "deployment",
                "docking-serve",
                "-o",
                "json",
            )
        )

        available = deployment["status"]["availableReplicas"]

        assert available == 4

        print("ResourceQuota: PASSED")

        report = {
            "namespace": namespace,
            "initial": initial,
            "config_changed": changed,
            "after_recreation": recreated,
            "pvc_phase": pvc_after["status"]["phase"],
            "same_persistent_volume": True,
            "same_model_sha256": True,
            "requested_replicas": 5,
            "available_replicas": available,
            "quota_rejection": quota_message,
        }

    finally:
        kube(
            "delete",
            "namespace",
            namespace,
            "--wait=true",
            "--timeout=240s",
        )

        print(f"Deleted namespace: {namespace}")

    report["namespace_deleted"] = True

    output = ROOT / "docs/kubernetes-checks/hw12.json"

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print("All Kubernetes checks passed!")


if __name__ == "__main__":
    main()
