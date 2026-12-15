
import base64
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from vial_classifier.config import ImageConfig
from vial_classifier.data.transforms import build_inference_transform
from vial_classifier.model.cnn import SimpleCNN


class SimpleLoggingWrapper(mlflow.pyfunc.PythonModel):

    def __init__(
        self,
        image_config: ImageConfig,
        threshold: float,
        log_path: Path,
        model_path: Path | None = None,
    ) -> None:
        self.image_config = image_config
        self.threshold = threshold
        self.log_path = Path(log_path)
        self.model_path = Path(model_path) if model_path is not None else None

        # MLflow can serialize the wrapper, but the checkpoint is loaded later
        # by load_context when serving starts
        self.model: torch.nn.Module | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Use the same deterministic preprocessing as training/evaluation.
        self.transform = build_inference_transform(image_config)

    def load_context(self, context: Any) -> None:
        """Load the CNN checkpoint once when MLflow loads the model."""
        checkpoint_path = self.model_path

        # MLflow artifacts are the portable option for deployment. When
        # provided, use the checkpoint bundled with the logged MLflow model.
        if context is not None and getattr(context, "artifacts", None):
            checkpoint_path = Path(context.artifacts["model_checkpoint"])

        if checkpoint_path is None or not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        self.model = SimpleCNN()

        # Support either a training checkpoint containing model_state_dict
        # or a state dictionary saved directly.
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        # create  log directory at startup not during each prediction
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _decode_image(self, image_input: Any) -> tuple[Image.Image, str]:
        """Decode bytes, base64, or a local path into an RGB image."""
        if isinstance(image_input, bytes):
            image = Image.open(BytesIO(image_input)).convert("RGB")
            identifier = "<bytes>"

        elif isinstance(image_input, Path):
            image = Image.open(image_input).convert("RGB")
            identifier = image_input.name

        elif isinstance(image_input, str):

            # Only attempt filesystem lookup for short strings.
            # Long strings are treated as base64 image data.
            is_local_file = False

            if len(image_input) < 255:
                try:
                    candidate = Path(image_input)
                    is_local_file = candidate.is_file()
                except OSError:
                    is_local_file = False

            if is_local_file:
                image = Image.open(candidate).convert("RGB")
                identifier = candidate.name

            else:
                try:
                    image_bytes = base64.b64decode(
                        image_input,
                        validate=True,
                    )

                    image = Image.open(
                        BytesIO(image_bytes)
                    ).convert("RGB")

                    identifier = "<base64-image>"

                except (ValueError, UnidentifiedImageError) as exc:
                    raise ValueError(
                        "Invalid base64 image input."
                    ) from exc
        else:
            raise TypeError(
                "Each image must be bytes, a base64 string, or a local "
                f"path; received {type(image_input).__name__}."
            )

        return image, identifier

    def _append_log(self, entry: dict[str, Any]) -> None:
        """Append one JSON record to the newline-delimited log."""
        try:
            with self.log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(entry) + "\n")
        except OSError as exc:
            # A logging failure should not silently invalidate a prediction.
            print(f"Warning: could not append inference log: {exc}")

    def _get_inputs(self, model_input: Any) -> list[Any]:
        """Extract a batch from the supported request shapes."""
        if isinstance(model_input, dict):
            if "instances" in model_input:
                model_input = model_input["instances"]
            elif "data" in model_input:
                model_input = model_input["data"]
            elif "inputs" in model_input:
                model_input = model_input["inputs"]
            else:
                raise ValueError(
                    "Input dictionary must contain 'instances', 'data', "
                    "or 'inputs'."
                )

        if isinstance(model_input, np.ndarray):
            model_input = model_input.tolist()

        if isinstance(model_input, (list, tuple)):
            return list(model_input)

        # A single path, base64 string, or bytes object is a one-item batch.
        return [model_input]

    def predict(self, context:Any, model_input:list[str]) -> dict[str, Any]:
        """Return predictions and confidences for one or more images."""
        if self.model is None:
            self.load_context(context)

        assert self.model is not None  # Established by load_context above.
        image_inputs = self._get_inputs(model_input)
        timestamp = datetime.now(timezone.utc).isoformat()

        predictions: list[int | None] = []
        confidences: list[float | None] = []
        raw_outputs: list[float | None] = []

        for image_input in image_inputs:
            try:
                image, identifier = self._decode_image(image_input)
                image_tensor = self.transform(image).unsqueeze(0).to(self.device)

                with torch.inference_mode():
                    logits = self.model(image_tensor)
                    probability = torch.sigmoid(logits).item()

                prediction = int(probability >= self.threshold)
                confidence = round(float(probability), 4)

                predictions.append(prediction)
                confidences.append(confidence)
                raw_outputs.append(confidence)

                self._append_log(
                    {
                        "timestamp": timestamp,
                        "image_identifier": identifier,
                        "prediction": prediction,
                        "confidence": float(probability),
                    }
                )

            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                # Keep batch results aligned with batch inputs. An invalid
                # image produces null values for that item.
                print(f"Could not process one inference input: {exc}")
                predictions.append(None)
                confidences.append(None)
                raw_outputs.append(None)

        return {
            "predictions": predictions,
            "confidences": confidences,
            "raw_outputs": raw_outputs,
            "num_samples": len(image_inputs),
        }
