"""The prediction format end to end, with a real saved model instead of fakes.

An (untrained) SimpleCNN is wrapped in SimpleLoggingWrapper and saved as an MLflow
pyfunc model, the way training logs it. It is loaded back and run on image files
through predict_images, and its output is fed to scripts/validate_model.py: the chain
CI's model validation depends on.
"""

import csv
import importlib.util
import json
from pathlib import Path

import mlflow.pyfunc
from PIL import Image
import pytest
import torch

from vial_classifier.modeling.model import SimpleCNN
from vial_classifier.modeling.predict import predict_images
from vial_classifier.modeling.wrapper import SimpleLoggingWrapper

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_model.py"
spec = importlib.util.spec_from_file_location("validate_model", SCRIPT)
assert spec is not None and spec.loader is not None
validate_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validate_model)

# Listed in this order in metadata.csv, which is not alphabetical on purpose
IMAGES = {"vial_b.jpg": (200, 30, 30), "vial_a.jpg": (30, 200, 30), "vial_c.jpg": (30, 30, 200)}


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("export") / "model"
    mlflow.pyfunc.save_model(
        path=str(path),
        python_model=SimpleLoggingWrapper(model=SimpleCNN()),
        pip_requirements=[],  # skip requirement inference: the test never installs it
    )
    return path


@pytest.fixture
def images_dir(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    for name, color in IMAGES.items():
        Image.new("RGB", (160, 77), color=color).save(folder / name, format="JPEG")
    with open(folder / "metadata.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "class"])
        writer.writerows([name, 0] for name in IMAGES)
    return folder


@pytest.fixture(autouse=True)
def work_dir(tmp_path, monkeypatch):
    # The wrapper writes its inference log relative to the working directory
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_predictions_are_keyed_by_filename_in_metadata_order(model_dir, images_dir):
    predictions = predict_images(model_dir, images_dir)

    assert list(predictions) == list(IMAGES)


def test_each_prediction_is_a_class_and_a_rounded_probability(model_dir, images_dir):
    for prediction in predict_images(model_dir, images_dir).values():
        assert set(prediction) == {"prediction", "confidence"}
        assert type(prediction["prediction"]) is int
        assert prediction["prediction"] in (0, 1)
        assert type(prediction["confidence"]) is float
        assert 0.0 <= prediction["confidence"] <= 1.0
        assert round(prediction["confidence"], 4) == prediction["confidence"]


def test_predictions_use_the_wrappers_default_threshold(model_dir, images_dir):
    # The logged wrapper keeps the notebook's 0.5, not the tuned threshold
    for prediction in predict_images(model_dir, images_dir).values():
        assert prediction["prediction"] == int(prediction["confidence"] >= 0.5)


def test_an_unreadable_image_gives_none_in_its_place(model_dir, images_dir):
    (images_dir / "vial_b.jpg").write_bytes(b"not a jpeg")

    predictions = predict_images(model_dir, images_dir)

    assert predictions["vial_b.jpg"] == {"prediction": None, "confidence": None}
    assert predictions["vial_a.jpg"]["prediction"] in (0, 1)


def test_the_model_answers_like_the_serving_endpoint(model_dir, images_dir):
    model = mlflow.pyfunc.load_model(str(model_dir))
    image = (images_dir / "vial_a.jpg").read_bytes()

    response = model.predict({"instances": [image, image]})

    assert set(response) == {"predictions", "confidences", "raw_outputs", "num_samples"}
    assert response["num_samples"] == 2
    assert response["predictions"][0] == response["predictions"][1]
    assert response["raw_outputs"] == response["confidences"]
    json.dumps(response)  # what the scoring server sends back must be JSON


def test_each_prediction_is_logged_for_drift_detection(model_dir, images_dir, work_dir):
    predict_images(model_dir, images_dir)

    log = json.loads((work_dir / "artifacts" / "inference_log.json").read_text())
    assert len(log) == len(IMAGES)
    for entry in log:
        assert {"timestamp", "prediction", "confidence", "raw_output"} <= set(entry)


def test_predictions_round_trip_through_the_validation_files(model_dir, images_dir, tmp_path):
    predictions = predict_images(model_dir, images_dir)
    output_dir = tmp_path / "validation"

    # First run without an expected file: fails, but writes one in the expected format
    first = validate_model.validate(predictions, tmp_path / "missing.csv", output_dir, 1e-3)
    written = output_dir / "expected_predictions.csv"
    second = validate_model.validate(predictions, written, tmp_path / "again", 1e-3)

    assert first["passed"] is False
    assert written.read_text().splitlines()[0] == "filename,prediction,confidence"
    assert validate_model.read_expected(written) == {
        name: {"prediction": p["prediction"], "confidence": p["confidence"]}
        for name, p in predictions.items()
    }
    assert second == {
        "passed": True,
        "reason": None,
        "num_images": len(IMAGES),
        "tolerance": 1e-3,
        "mismatches": [],
    }
