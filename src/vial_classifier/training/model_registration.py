import time

from mlflow.entities.model_registry.model_version_status import ModelVersionStatus
from mlflow.tracking.client import MlflowClient

import mlflow


def wait_until_ready(
    client: MlflowClient,
    model_name: str,
    model_version: str,
    max_attempts: int = 10,
) -> bool:
    """Wait until a registered model version is READY."""
    for attempt in range(max_attempts):
        try:
            details = client.get_model_version(
                name=model_name,
                version=model_version,
            )
            status = ModelVersionStatus.from_string(details.status)
            print(f"Model status: {ModelVersionStatus.to_string(status)}")

            if status == ModelVersionStatus.READY:
                print(f"Model {model_name} version {model_version} is READY")
                return True

        except Exception as exc:
            print(
                f"Error checking model status "
                f"(attempt {attempt + 1}/{max_attempts}): {exc}"
            )

        time.sleep(1)

    print(
        f"Model {model_name} version {model_version} did not become READY "
        f"after {max_attempts} attempts"
    )
    return False


def register_model_version(
    run_id: str,
    model_name: str,
    max_attempts: int = 10,
) -> dict[str, str]:
    """Register a logged PyFunc model and assign deployment metadata."""
    model_uri = f"runs:/{run_id}/model_pyfunc"

    model_details = mlflow.register_model(
        model_uri=model_uri,
        name=model_name,
    )

    client = MlflowClient()
    version = str(model_details.version)

    if not wait_until_ready(
        client=client,
        model_name=model_details.name,
        model_version=version,
        max_attempts=max_attempts,
    ):
        raise TimeoutError(
            f"Model {model_details.name} version {version} "
            "did not become READY."
        )

    client.set_model_version_tag(
        model_name,
        version,
        "deployed_to",
        "staging",
    )
    client.set_model_version_tag(
        model_name,
        version,
        "task",
        "classification",
    )
    client.set_registered_model_alias(
        name=model_name,
        alias="staging",
        version=version,
    )
    client.set_registered_model_alias(
        name=model_name,
        alias="best",
        version=version,
    )

    print(f"Registered model: {model_details.name}")
    print(f"Version: {version}")
    print("Aliases: staging, best")

    return {
        "name": model_details.name,
        "version": version,
    }
