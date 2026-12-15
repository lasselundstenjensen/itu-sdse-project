import argparse
import torch

from vial_classifier.config import (
    ImageConfig,
    MLflowConfig,
    ProjectPaths,
    TrainingConfig,
)
from vial_classifier.data.dataset import (
    create_dataloaders,
    load_image_dataset,
    split_dataset,
)
from vial_classifier.paths import ensure_directories
from vial_classifier.training.mlflow_tracking import setup_mlflow_tracking
from vial_classifier.training.pipeline import run_training
from vial_classifier.training.status_report import print_training_summary
from vial_classifier.training.model_registration import register_model_version
from vial_classifier.training.pickle_export import export_validator_model

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the vial classifier.")
    parser.add_argument("--num_epochs", type=int, default=10)    
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    paths = ProjectPaths()
    ensure_directories(paths)

    training_config = TrainingConfig(
        batch_size=args.batch_size,
        random_state=args.random_state,
        num_epochs=args.num_epochs,
    )
    image_config = ImageConfig()
    mlflow_config = MLflowConfig()

    #configuring where mlflow should store a run's information
    setup_mlflow_tracking(mlflow_config)

    image_dataset = load_image_dataset(paths)
    train_records, val_records, test_records = split_dataset(
        image_dataset,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=training_config.random_state,
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        train_records,
        val_records,
        test_records,
        image_config=image_config,
        training_config=training_config,
    )

    print(
        f"Prepared loaders: {len(train_loader)} training batches, "
        f"{len(val_loader)} validation batches, "
        f"{len(test_loader)} test batches."
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device) 

    training_result=run_training(
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    training_config=training_config,
    image_config=image_config,
    paths=paths,
    device=device,
)
    export_validator_model(
    model=training_result["model"],
    image_config=image_config,
    threshold=training_result["optimal_threshold"],
    output_path=paths.artifact_dir / "model.pkl",
)
    
    registration = register_model_version(
    run_id=training_result["training_run_id"],
    model_name=mlflow_config.model_name,
)

    print_training_summary(
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    optimal_threshold=training_result["optimal_threshold"],
    test_results=training_result["test_results"],
    model_name=registration["name"],
    model_version=registration["version"],
)



if __name__ == "__main__":
    main()
