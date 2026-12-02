from pathlib import Path
import mlflow
from vial_classifier.config import MLflowConfig

def setup_mlflow_tracking(config: MLflowConfig) -> None:
    """Configure local MLflow tracking and select the experiment."""
    config.state_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.tracking_uri)

    if not config.experiment_name:
        return

    experiment = mlflow.get_experiment_by_name(config.experiment_name)
    if experiment is None:
        mlflow.create_experiment(
            config.experiment_name,
            artifact_location=config.artifact_location,
        )

    mlflow.set_experiment(config.experiment_name)