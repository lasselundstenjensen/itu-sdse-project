import base64
import cloudpickle
import torch

from io import BytesIO
from pathlib import Path
from PIL import Image

from vial_classifier.data.transforms import build_inference_transform


class ValidatorModel:
    """
    Self-contained prediction wrapper for the course validator.

    Accepts base64-encoded images and returns binary predictions.
    """

    def __init__(self, model, image_config, threshold):

        # Keep the trained CNN inside the wrapper
        self.model = model.to("cpu")
        self.model.eval()

        # Keep preprocessing configuration
        self.image_config = image_config
        self.threshold = threshold

        # Use the same preprocessing as training
        self.transform = build_inference_transform(image_config)

    def predict(self, context, model_input):

        images = model_input["instances"]

        predictions = []

        for image_b64 in images:

            # Decode base64 image
            image_bytes = base64.b64decode(image_b64)

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            # Preprocess image
            image_tensor = (
                self.transform(image)
                .unsqueeze(0)
            )

            # Run inference
            with torch.inference_mode():

                logits = self.model(image_tensor)

                probability = torch.sigmoid(
                    logits
                ).item()

            prediction = int(
                probability >= self.threshold
            )

            predictions.append(prediction)

        return {
            "predictions": predictions
        }


def export_validator_model(
    model,
    image_config,
    threshold,
    output_path,
):
    """
    Export a standalone validator-compatible model.pkl.
    """

    import vial_classifier
    import vial_classifier.model.cnn
    import vial_classifier.data.transforms

    # Serialize project code by value
    for module in (
        vial_classifier,
        vial_classifier.model.cnn,
        vial_classifier.data.transforms,
    ):
        cloudpickle.register_pickle_by_value(module)

    validator_model = ValidatorModel(
        model=model,
        image_config=image_config,
        threshold=threshold,
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("wb") as f:
        cloudpickle.dump(validator_model, f)

    print(
        f"Validator model exported to {output_path}"
    )