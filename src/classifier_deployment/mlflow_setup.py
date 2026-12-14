import mlflow
from pathlib import Path

def setup_mlflow_tracking(
    tracking_uri: str,
    artifact_location: str,
    experiment_name: str | None = None,
):
    Path(artifact_location).mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)

    if experiment_name is None:
        return

    experiment = mlflow.get_experiment_by_name(experiment_name)

    if experiment is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location=artifact_location,
        )

    mlflow.set_experiment(experiment_name)