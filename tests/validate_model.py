"""Validate generated model artifacts and held-out predictions."""

import csv
import json
import math
from pathlib import Path

import mlflow.pyfunc
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from vial_classifier.modeling.model import SimpleCNN


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "output" / "artifacts"
MODEL_DIR = ROOT / "output" / "models" / "model"
TEST_DIR = ROOT / "data" / "test"
GENERATED_TEST_DIR = ROOT / "output" / "test-data"


def validate_artifacts():
    """Check that all required artifacts exist."""

    required_files = [
        ARTIFACTS / "vial_cnn_model.pth",
        ARTIFACTS / "model_results.json",
        ARTIFACTS / "class_names.json",
        ARTIFACTS / "image_statistics.json",
        ARTIFACTS / "drift_baseline_stats.json",
        MODEL_DIR / "MLmodel",
        MODEL_DIR / "python_model.pkl",
        MODEL_DIR / "requirements.txt",
        MODEL_DIR / "version.json",
        MODEL_DIR / "conda.yaml",
        MODEL_DIR / "python_env.yaml",
    ]

    for path in required_files:
        assert path.is_file(), f"Missing artifact: {path}"
        assert path.stat().st_size > 0, f"Empty artifact: {path}"
        print(f"PASS: {path.name}")


def validate_checkpoint():
    """Check that the trained PyTorch model can be restored."""

    checkpoint = torch.load(
        ARTIFACTS / "vial_cnn_model.pth",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["architecture"] == "SimpleCNN"
    assert checkpoint["num_classes"] == 2

    threshold = checkpoint["threshold"]
    assert 0 < threshold < 1

    model = SimpleCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        sample = torch.zeros(1, 3, 64, 64)
        output = model(sample)

    assert output.shape == (1, 1)
    assert torch.isfinite(output).all()

    print("PASS: PyTorch checkpoint loaded")


def validate_metrics():
    """Validate the saved training evaluation metrics."""

    results = json.loads(
        (ARTIFACTS / "model_results.json").read_text()
    )

    metrics = [
        "accuracy",
        "f1_score",
        "precision",
        "recall",
        "roc_auc",
    ]

    for metric in metrics:
        value = results[metric]

        assert isinstance(value, (int, float))
        assert math.isfinite(value)
        assert 0 <= value <= 1

        print(f"{metric}: {value:.4f}")

    print("PASS: Evaluation metrics are valid")


def validate_drift_baseline():
    """Check the monitoring baseline structure."""

    baseline = json.loads(
        (ARTIFACTS / "drift_baseline_stats.json").read_text()
    )

    required_sections = [
        "image_statistics",
        "class_distribution",
        "prediction_distribution",
        "confidence_statistics",
        "embedding_statistics",
    ]

    for section in required_sections:
        assert section in baseline, f"Missing section: {section}"

    assert baseline["class_distribution"]["total"] > 0
    assert len(baseline["embedding_statistics"]["mean"]) == 128
    assert len(baseline["embedding_statistics"]["std"]) == 128

    print("PASS: Drift baseline structure")


def validate_inference():
    """Run the exported model on held-out images."""

    # GitHub Actions supplies the Dagger export under output/test-data. The
    # Dagger validator also mounts this data at data/test for local runs.
    test_dir = (
        GENERATED_TEST_DIR
        if (GENERATED_TEST_DIR / "metadata.csv").is_file()
        else TEST_DIR
    )
    metadata_path = test_dir / "metadata.csv"

    assert metadata_path.is_file(), "Test metadata missing"

    with metadata_path.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    assert rows, "No test images found"

    model = mlflow.pyfunc.load_model(str(MODEL_DIR))

    labels = []
    predictions = []

    for row in rows:
        image_path = test_dir / row["filename"]

        assert image_path.is_file(), f"Missing image: {image_path}"

        result = model.predict([image_path.read_bytes()])

        assert result["num_samples"] == 1

        prediction = result["predictions"][0]
        confidence = result["confidences"][0]

        assert prediction in (0, 1)
        assert confidence is not None
        assert math.isfinite(confidence)
        assert 0 <= confidence <= 1

        actual = int(row["class"])
        assert actual in (0, 1), "Invalid test label"

        labels.append(actual)
        predictions.append(prediction)

        print(
            f"{image_path.name}: "
            f"actual={actual}, "
            f"predicted={prediction}, "
            f"confidence={confidence:.4f}"
        )

    assert set(labels) == {0, 1}, "Both test classes required"

    accuracy = accuracy_score(labels, predictions)
    balanced_accuracy = balanced_accuracy_score(labels, predictions)
    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )

    print("\nHELD-OUT MODEL RESULTS")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(labels, predictions, labels=[0, 1]))

    print(
        classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=["good", "defective"],
            zero_division=0,
        )
    )

    # Report model quality separately from technical validation.
    # No minimum performance threshold is specified in the assignment.
    if len(set(predictions)) != 2:
        print(
            "WARNING: Model predicts only one class. "
            "This is a model performance concern, "
            "not a technical artifact validation failure."
        )

    print("PASS: Held-out technical inference validation")


def main():
    print("Starting model artifact validation\n")

    validate_artifacts()
    validate_checkpoint()
    validate_metrics()
    validate_drift_baseline()
    validate_inference()

    print("\nALL TECHNICAL ARTIFACT VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()
