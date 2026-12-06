import json

import mlflow
import numpy as np
import torch

from vial_classifier.config import ProjectPaths, MLflowConfig
from vial_classifier.model.cnn import SimpleCNN
from vial_classifier.monitoring.baseline import compute_baseline_statistics
from vial_classifier.training.evaluation import evaluate_cnn_model
from vial_classifier.training.threshold import tune_threshold
from vial_classifier.training.trainer import train_cnn_model
from vial_classifier.serving.wrapper import SimpleLoggingWrapper

def save_and_log_model_artifacts(
    model,
    test_results,
    optimal_threshold,
    image_config,
    paths: ProjectPaths,
):
    """Save the CNN checkpoint and results, then log the PyFunc model"""
    artifacts_dir = paths.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = artifacts_dir / "vial_classifier.pt"
    results_path = artifacts_dir / "test_results.json"
    inference_log_path = artifacts_dir / "inference.jsonl"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": SimpleCNN.__name__,
            "input_shape": (
                3,
                image_config.image_size,
                image_config.image_size,
            ),
            "output_shape": (1,),
            "threshold": optimal_threshold,
            "num_classes": image_config.num_classes,
        },
        checkpoint_path,
    )

    with results_path.open("w", encoding="utf-8") as results_file:
        json.dump(test_results, results_file, indent=2)

    mlflow.log_artifact(str(checkpoint_path), "model")
    mlflow.log_artifact(str(results_path), "results")
    mlflow.log_param("classification_threshold", optimal_threshold)

    wrapper = SimpleLoggingWrapper(
        image_config=image_config,
        threshold=optimal_threshold,
        log_path=inference_log_path,
        model_path=checkpoint_path,
    )

    mlflow.pyfunc.log_model(
        name="model_pyfunc",
        python_model=wrapper,
        artifacts={"model_checkpoint": str(checkpoint_path)},
    )

    return {
        "checkpoint_path": checkpoint_path,
        "results_path": results_path,
    }



def run_training(
    train_loader,
    val_loader,
    test_loader,
    training_config,
    image_config,
    mlflow_config,
    paths: ProjectPaths,
    device,
):
    torch.manual_seed(training_config.random_state)
    np.random.seed(training_config.random_state)

    # Count model parameters for MLflow logging.
    model_for_counting = SimpleCNN(num_classes=image_config.num_classes)
    total_parameters = sum(
        parameter.numel() for parameter in model_for_counting.parameters()
    )
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model_for_counting.parameters()
        if parameter.requires_grad
    )

    # The context manager starts the MLflow run and ends it when this block exits.
    with mlflow.start_run(run_name="cnn-training") as run:
        training_run_id = run.info.run_id
        mlflow.log_params({
            "model_architecture": "SimpleCNN",
            "batch_size": training_config.batch_size,
            "epochs": training_config.epochs,
            "learning_rate": training_config.learning_rate,
            "initial_threshold": training_config.threshold,
            "num_classes": image_config.num_classes,
            "image_size": str(image_config.image_size),
            "random_state": training_config.random_state,
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
        })

        model, history = train_cnn_model(
            train_loader,
            val_loader,
            training_config=training_config,
            device=device,
        )

        optimal_threshold = tune_threshold(
            model,
            val_loader,
            device=device,
        )

        test_results = evaluate_cnn_model(
            model,
            test_loader,
            device=device,
            threshold=optimal_threshold,
        )

        mlflow.log_metric("optimal_threshold", optimal_threshold)

        # Assumes test_results is a dictionary of numeric metrics.
        mlflow.log_metrics({
            f"test_{name}": float(value)
            for name, value in test_results.items()
            if isinstance(value, (int, float))
        })

        # Compute the validation-set baseline for later drift comparisons.
        baseline_stats = compute_baseline_statistics(
            model,
            val_loader,
            device=device,
            threshold=optimal_threshold,
        )

        drift_baseline_stats_path = (
            paths.artifacts_dir / "drift_baseline_stats.json"
        )
        drift_baseline_stats_path.parent.mkdir(parents=True, exist_ok=True)

        with drift_baseline_stats_path.open("w", encoding="utf-8") as f:
            json.dump(baseline_stats, f, indent=2)

        mlflow.log_metric(
            "baseline_image_mean_r",
            baseline_stats["image_statistics"]["mean_r"],
        )
        mlflow.log_metric(
            "baseline_image_mean_g",
            baseline_stats["image_statistics"]["mean_g"],
        )
        mlflow.log_metric(
            "baseline_image_mean_b",
            baseline_stats["image_statistics"]["mean_b"],
        )
        mlflow.log_metric(
            "baseline_image_std_r",
            baseline_stats["image_statistics"]["std_r"],
        )
        mlflow.log_metric(
            "baseline_image_std_g",
            baseline_stats["image_statistics"]["std_g"],
        )
        mlflow.log_metric(
            "baseline_image_std_b",
            baseline_stats["image_statistics"]["std_b"],
        )
        mlflow.log_metric(
            "baseline_class_0_count",
            baseline_stats["class_distribution"]["class_0_count"],
        )
        mlflow.log_metric(
            "baseline_class_1_count",
            baseline_stats["class_distribution"]["class_1_count"],
        )
        mlflow.log_metric(
            "baseline_confidence_mean",
            baseline_stats["confidence_statistics"]["mean"],
        )
        mlflow.log_metric(
            "baseline_confidence_std",
            baseline_stats["confidence_statistics"]["std"],
        )
        mlflow.log_artifact(
            str(drift_baseline_stats_path),
            "drift_detection",
        )

        model_artifact_paths = save_and_log_model_artifacts(
            model=model,
            test_results=test_results,
            optimal_threshold=optimal_threshold,
            image_config=image_config,
            paths=paths,
        )


    return {
        "model": model,
        "history": history,
        "optimal_threshold": optimal_threshold,
        "test_results": test_results,
        "baseline_stats": baseline_stats,
        "drift_baseline_stats_path": drift_baseline_stats_path,
        "model_artifact_paths": model_artifact_paths,
        "training_run_id": training_run_id
    }
    
