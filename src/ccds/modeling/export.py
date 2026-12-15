import shutil
import tempfile
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import cloudpickle
import torch

import ccds.modeling.model as model_module
import ccds.serving.wrapper as wrapper_module

from ccds.modeling.train import load_checkpoint
from ccds.serving.wrapper import SimpleLoggingWrapper


def export_model():
    checkpoint_path = Path("artifacts/vial_cnn_model.pth")
    output_path = Path("artifacts/model.pkl")

    model, checkpoint = load_checkpoint(checkpoint_path)

    wrapper = SimpleLoggingWrapper(
        model=model,
        threshold=float(checkpoint["threshold"]),
    )

    wrapper.device = torch.device("cpu")
    wrapper.load_context(None)

    # Include our custom classes in the exported model.
    cloudpickle.register_pickle_by_value(model_module)
    cloudpickle.register_pickle_by_value(wrapper_module)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as f:
        cloudpickle.dump(wrapper, f)

 # Save version information for the /version endpoint.
    version_info = {
        "model_version": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "trained_at": datetime.fromtimestamp(
            checkpoint_path.stat().st_mtime,
            tz=timezone.utc,
        ).isoformat(),
    }

    with open(output_path.parent / "version.json", "w") as f:
        json.dump(version_info, f, indent=2)

    # Save the model in MLflow format for serving.
    export_dir = Path("models/model")
    export_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=export_dir.parent) as tmp:
        saved_model = Path(tmp) / "model"

        mlflow.pyfunc.save_model(
            path=str(saved_model),
            python_model=wrapper,
        )

        if export_dir.exists():
            shutil.rmtree(export_dir)

        shutil.move(str(saved_model), str(export_dir))

    print(f"Threshold: {wrapper.threshold}")
    print(f"Model exported to {output_path}")


if __name__ == "__main__":
    export_model()