"""Training step: train the CNN and save the model artifacts.

This is the decomposed version of the training part of
notebooks/01_training.ipynb (dataloaders, image statistics, training loop,
threshold tuning, test evaluation and saving). It reads the splits written by
the data preparation step, so the pipeline is:

    uv run python -m src.dataset          # download the images
    uv run python -m src.features         # validate + split -> data/processed/
    uv run python -m src.modeling.train   # train -> artifacts/

Every seed is set at the same point as in the notebook, so the checkpoint is
identical to the one the notebook produces on the same platform
(see docs/baseline.md).
"""

import json
from pathlib import Path

from loguru import logger
import mlflow
import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import typer

from src.config import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_NAMES_PATH,
    EARLY_STOP_PATIENCE,
    EXPERIMENT_NAME,
    IMAGE_SIZE,
    IMAGE_STATISTICS_PATH,
    LEARNING_RATE,
    MLFLOW_ARTIFACT_LOCATION,
    MLFLOW_STATE_DIR,
    MLFLOW_TRACKING_URI,
    MODEL_RESULTS_PATH,
    NUM_CLASSES,
    NUM_EPOCHS,
    PROCESSED_DATA_DIR,
    PYTORCH_MODEL_PATH,
    RANDOM_STATE,
    RAW_IMAGES_DIR,
    SCHEDULER_PATIENCE,
    THRESHOLD,
)
from src.features import GlassVialDataset, get_transforms
from src.modeling.evaluate import evaluate_cnn_model, tune_threshold
from src.modeling.model import SimpleCNN

app = typer.Typer()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_dataloaders(
    processed_dir: Path = PROCESSED_DATA_DIR,
    images_dir: Path = RAW_IMAGES_DIR,
    batch_size: int = BATCH_SIZE,
):
    """Build the train / val / test loaders from the split csv files.

    Only the training set gets augmentation. num_workers=0 and shuffling only
    the training set are the same settings as the notebook.
    """
    train_transforms, eval_transforms = get_transforms()
    train_data = GlassVialDataset(processed_dir / "train.csv", images_dir, train_transforms)
    val_data = GlassVialDataset(processed_dir / "val.csv", images_dir, eval_transforms)
    test_data = GlassVialDataset(processed_dir / "test.csv", images_dir, eval_transforms)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0)
    logger.info(f"Batches: train {len(train_loader)}, val {len(val_loader)}, test {len(test_loader)}")
    return train_loader, val_loader, test_loader


def calculate_image_statistics(data_loader) -> dict:
    """Mean and standard deviation per channel over a dataset (saved as an artifact)."""
    total_mean = np.zeros(3)
    total_std = np.zeros(3)
    total_samples = 0

    for images, _ in data_loader:
        batch = images.numpy()
        batch_size = batch.shape[0]
        # (batch, channels, h, w) -> (batch, pixels, channels)
        batch = batch.transpose(0, 2, 3, 1).reshape(batch_size, -1, 3)
        total_mean += batch.mean(axis=1).sum(axis=0)
        total_std += batch.std(axis=1).sum(axis=0)
        total_samples += batch_size

    return {
        "mean": (total_mean / total_samples).tolist(),
        "std": (total_std / total_samples).tolist(),
        "total_samples": total_samples,
    }


def run_epoch(model, data_loader, criterion, device, threshold, optimizer=None):
    """One pass over data_loader. Trains when an optimizer is given, otherwise only evaluates.

    Returns (mean loss, accuracy, true labels, predicted labels).
    """
    training = optimizer is not None
    model.train(training)
    running_loss, correct, total = 0.0, 0, 0
    all_labels, all_preds = [], []

    with torch.set_grad_enabled(training):
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.float().to(device).view(-1, 1)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            predicted = (torch.sigmoid(logits) >= threshold).float().view(-1)
            total += labels.size(0)
            correct += (predicted == labels.view(-1)).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return running_loss / len(data_loader), correct / total, all_labels, all_preds


def train_cnn_model(
    train_loader,
    val_loader,
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    device=None,
    random_seed: int = RANDOM_STATE,
    threshold: float = THRESHOLD,
    early_stop_patience: int = EARLY_STOP_PATIENCE,
    scheduler_patience: int = SCHEDULER_PATIENCE,
):
    """Train SimpleCNN and return (model with the best weights, history).

    Same recipe as the notebook:
    - BCEWithLogitsLoss with pos_weight = negatives / positives (the classes are imbalanced)
    - Adam, and the learning rate is halved when validation macro-F1 stops improving
    - the best epoch is chosen by validation macro-F1, with early stopping
    Metrics are logged to MLflow when a run is active.
    """
    device = device or get_device()
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    model = SimpleCNN().to(device)

    train_labels = train_loader.dataset.labels
    num_positive = int(sum(train_labels))
    num_negative = len(train_labels) - num_positive
    pos_weight = torch.tensor([num_negative / num_positive], dtype=torch.float32, device=device)
    logger.info(f"Class counts clean={num_negative}, defective={num_positive}, pos_weight={pos_weight.item():.4f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=scheduler_patience
    )

    history = {
        "train_loss": [], "val_loss": [],
        "train_accuracy": [], "val_accuracy": [],
        "train_f1": [], "val_f1": [], "val_f1_macro": [],
        "best_val_f1_macro": 0.0, "best_model_state": None,
    }
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        train_loss, train_acc, y_train, p_train = run_epoch(
            model, train_loader, criterion, device, threshold, optimizer
        )
        val_loss, val_acc, y_val, p_val = run_epoch(model, val_loader, criterion, device, threshold)

        train_f1 = f1_score(y_train, p_train, average="binary")
        val_f1 = f1_score(y_val, p_val, average="binary")
        val_f1_macro = f1_score(y_val, p_val, average="macro")

        for key, value in (
            ("train_loss", train_loss), ("val_loss", val_loss),
            ("train_accuracy", train_acc), ("val_accuracy", val_acc),
            ("train_f1", train_f1), ("val_f1", val_f1), ("val_f1_macro", val_f1_macro),
        ):
            history[key].append(value)

        scheduler.step(val_f1_macro)

        if val_f1_macro > history["best_val_f1_macro"]:
            history["best_val_f1_macro"] = val_f1_macro
            # copy, otherwise the "best" weights keep changing with the model
            history["best_model_state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stop_patience:
                logger.info(f"Early stopping: no macro-F1 improvement for {early_stop_patience} epochs")
                break

        logger.info(
            f"Epoch {epoch + 1}/{num_epochs} lr={optimizer.param_groups[0]['lr']:.6f} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} f1 {train_f1:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f} macro-f1 {val_f1_macro:.4f}"
        )
        if mlflow.active_run():
            mlflow.log_metrics(
                {
                    "train_loss": train_loss, "val_loss": val_loss,
                    "train_accuracy": train_acc, "val_accuracy": val_acc,
                    "train_f1_score": train_f1, "val_f1_score": val_f1,
                    "val_f1_macro": val_f1_macro,
                },
                step=epoch,
            )

    if history["best_model_state"] is not None:
        model.load_state_dict(history["best_model_state"])
    logger.info(f"Training done, best val macro-F1 {history['best_val_f1_macro']:.4f}")
    return model, history


def save_checkpoint(model, threshold: float, path: Path = PYTORCH_MODEL_PATH) -> None:
    """Save the weights plus the tuned threshold (same format as the notebook)."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": SimpleCNN.__name__,
            "input_shape": (3, *IMAGE_SIZE),
            "output_shape": (1,),
            "threshold": threshold,
            "num_classes": NUM_CLASSES,
        },
        path,
    )


def save_json(data, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def setup_mlflow(experiment_name: str = EXPERIMENT_NAME) -> None:
    """Log to the local sqlite db (no tracking server needed)."""
    MLFLOW_STATE_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name, artifact_location=MLFLOW_ARTIFACT_LOCATION)
    mlflow.set_experiment(experiment_name)


@app.command()
def main(
    processed_dir: Path = PROCESSED_DATA_DIR,
    images_dir: Path = RAW_IMAGES_DIR,
    num_epochs: int = NUM_EPOCHS,
):
    """Train, tune the threshold, evaluate on the test set and save the artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    save_json(CLASS_NAMES, CLASS_NAMES_PATH)

    train_loader, val_loader, test_loader = create_dataloaders(processed_dir, images_dir)

    # The notebook seeds torch while splitting, before the image statistics
    # are computed over the (augmented, shuffled) training set.
    torch.manual_seed(RANDOM_STATE)
    save_json(calculate_image_statistics(train_loader), IMAGE_STATISTICS_PATH)

    setup_mlflow()
    with mlflow.start_run(run_name="training"):
        mlflow.log_params({
            "model_architecture": "SimpleCNN",
            "batch_size": BATCH_SIZE,
            "num_epochs": num_epochs,
            "learning_rate": LEARNING_RATE,
            "initial_threshold": THRESHOLD,
            "num_classes": NUM_CLASSES,
            "image_size": f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}",
            "random_seed": RANDOM_STATE,
            "total_parameters": sum(p.numel() for p in SimpleCNN().parameters()),
        })

        model, _ = train_cnn_model(train_loader, val_loader, num_epochs=num_epochs, device=device)
        threshold = tune_threshold(model, val_loader, device, THRESHOLD)
        test_results = evaluate_cnn_model(model, test_loader, device, threshold)

        save_checkpoint(model, threshold)
        save_json(test_results, MODEL_RESULTS_PATH)
        mlflow.log_param("classification_threshold", threshold)
        for path in (PYTORCH_MODEL_PATH, MODEL_RESULTS_PATH, CLASS_NAMES_PATH, IMAGE_STATISTICS_PATH):
            mlflow.log_artifact(str(path), "artifacts")

    logger.success(
        f"Model saved to {PYTORCH_MODEL_PATH} (threshold {threshold}, test F1 {test_results['f1_score']:.4f})"
    )


if __name__ == "__main__":
    app()
