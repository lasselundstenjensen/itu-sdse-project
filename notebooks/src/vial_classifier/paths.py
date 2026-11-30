from vial_classifier.config import ProjectPaths

def ensure_directories(paths: ProjectPaths) -> None:
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    paths.mlflow_state_dir.mkdir(parents=True, exist_ok=True)
    (paths.mlflow_state_dir / "artifacts").mkdir(
        parents=True,
        exist_ok=True,
    )
    paths.image_data_dir.mkdir(parents=True, exist_ok=True)
