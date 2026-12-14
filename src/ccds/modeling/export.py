from pathlib import Path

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

    print(f"Threshold: {wrapper.threshold}")
    print(f"Model exported to {output_path}")


if __name__ == "__main__":
    export_model()