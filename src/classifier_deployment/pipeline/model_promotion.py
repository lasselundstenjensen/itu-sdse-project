import time
import mlflow
from mlflow.tracking import MlflowClient


def wait_for_deployment(model_name: str, version: str | int, stage: str = "Staging", max_attempts: int = 20,) -> bool:

    client = MlflowClient()
    for _ in range(max_attempts):

        model_version_details = dict(
            client.get_model_version(
                name=model_name,
                version=str(version),
            )
        )

        current_stage = model_version_details["current_stage"]

        if current_stage == stage:
            print(f"Transition completed to {stage}")
            return True

        print(
            f"Waiting for transition to {stage} "
            f"(current: {current_stage})"
        )

        time.sleep(2)

    return False

def find_or_register_model(model_name: str, run_id: str, artifact_path: str,) -> str:
    
    client = MlflowClient()
    existing_versions = [
        mv
        for mv in client.search_model_versions(
            f"name='{model_name}'"
        )
        if mv.run_id == run_id
    ]

    if existing_versions:

        version = existing_versions[0].version

        return version

    model_details = mlflow.register_model(
        f"runs:/{run_id}/{artifact_path}",
        name=model_name,
    )

    version = model_details.version

    return version

def stage_model(
    model_name: str,
    version: str | int,
) -> None:
    client = MlflowClient()

    
    print("Trying to stage:", model_name, version, type(version),)
    model_version_details = dict(
        client.get_model_version(
            name=model_name,
            version=str(version),
        )
    )

    if model_version_details["current_stage"] == "Staging":
        return

    client.transition_model_version_stage(
        name=model_name,
        version=str(version),
        stage="Staging",
        archive_existing_versions=True,
    )

    wait_for_deployment(
        model_name,
        version,
        "Staging",
    )

def promote_model( model_name: str, version: str | int,) -> None:
    client = MlflowClient()

    client.transition_model_version_stage(
        name=model_name,
        version=str(version),
        stage="Production",
        archive_existing_versions=True,
    )

    wait_for_deployment(
        model_name,
        version,
        "Production",
    )

    client.set_registered_model_alias(
        name=model_name,
        alias="Production",
        version=str(version),
    )

    client.set_model_version_tag(
        model_name,
        str(version),
        "deployed_to",
        "production",
    )
