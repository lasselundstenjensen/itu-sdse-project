from vial_classifier.config import ImageConfig, ProjectPaths, TrainingConfig, MLflowConfig
from vial_classifier.paths import ensure_directories
from vial_classifier.training.mlflow_tracking import setup_mlflow_tracking
from vial_classifier.data.dataset import load_image_dataset
from vial_classifier.training.pipeline import run_training

def main() -> None:
    training_config = TrainingConfig()
    mlflow_config = MLflowConfig()
    setup_mlflow_tracking(mlflow_config)
    image_config = ImageConfig()
    paths = ProjectPaths()
    ensure_directories(paths)
    image_dataset = load_image_dataset(paths)

    run_training(
        training_config=training_config,
        image_config=image_config,
        paths=paths,
        
    )

if __name__ == "__main__":
    main()
