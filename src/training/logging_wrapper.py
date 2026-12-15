import base64
import json
import tempfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from ..config.constants import image_size, threshold, transform_mean, transform_std
from ..config.paths import inference_log_path
from .model_training import SimpleCNN


class SimpleLoggingWrapper(mlflow.pyfunc.PythonModel):
    """Wrapper that logs inference requests and returns predictions."""

    def __init__(self, model=None, model_path=None, log_path="artifacts/inference_log.json", threshold=threshold):
        self.model = None
        self.model_path = str(model_path) if model_path else None
        self.log_path = str(log_path)
        self.threshold = float(threshold)
        self.image_size = tuple(image_size)
        self.transform_mean = list(transform_mean)
        self.transform_std = list(transform_std)

        # Serialize weights to portable bytes (no C++ tensor pointers, no external file path needed)
        self.weights_bytes = None
        if model is not None:
            buf = BytesIO()
            torch.save(model.state_dict(), buf)
            self.weights_bytes = buf.getvalue()

    def get_raw_model(self):
        return self.model

    def load_context(self, context):
        print("Loading SimpleLoggingWrapper context...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.transform_mean, std=self.transform_std),
        ])
        try:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.log_path = str(Path(tempfile.gettempdir()) / "inference_log.json")

        if self.model is None:
            if self.weights_bytes is not None:
                checkpoint = torch.load(BytesIO(self.weights_bytes), map_location=self.device, weights_only=False)
                self.model = self._create_model_from_checkpoint(checkpoint)
            else:
                artifact_model_path = None
                if context is not None and getattr(context, "artifacts", None):
                    artifact_model_path = context.artifacts.get("model_path")
                target_path = artifact_model_path or self.model_path

                if target_path and Path(target_path).exists():
                    checkpoint = torch.load(target_path, map_location=self.device, weights_only=False)
                    self.model = self._create_model_from_checkpoint(checkpoint)
                else:
                    raise FileNotFoundError(f"Could not find model weights (path={target_path})")

        self.model.to(self.device)
        self.model.eval()

        # Warm up PyTorch forward pass without writing to inference_log.json
        with torch.no_grad():
            dummy_tensor = torch.zeros((1, 3, *self.image_size), device=self.device)
            _ = self.model(dummy_tensor)

        print("SimpleLoggingWrapper context loaded successfully!")

    def _create_model_from_checkpoint(self, checkpoint):
        architecture = checkpoint.get("architecture", "SimpleCNN")
        if architecture == "SimpleCNN":
            model = SimpleCNN()
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        return model

    def _get_timestamp_iso(self):
        return datetime.now(timezone.utc).isoformat()

    def _log_request(self, request_data):
        try:
            log_file = Path(self.log_path)
            logs = []
            if log_file.exists():
                with open(log_file, "r") as f:
                    try:
                        logs = json.load(f)
                        if not isinstance(logs, list):
                            logs = []
                    except json.JSONDecodeError:
                        logs = []

            logs.append(request_data)

            with open(log_file, "w") as f:
                json.dump(logs, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to log request: {e}")

    def preprocess_image(self, image_input):
        if isinstance(image_input, bytes):
            image = Image.open(BytesIO(image_input)).convert("RGB")
        elif isinstance(image_input, str):
            path = None
            try:
                candidate = Path(image_input)
                if candidate.exists():
                    path = candidate
            except OSError:
                path = None
            if path is not None:
                image = Image.open(path).convert("RGB")
            else:
                try:
                    decoded_bytes = base64.b64decode(image_input)
                    image = Image.open(BytesIO(decoded_bytes)).convert("RGB")
                except Exception as e:
                    raise ValueError(
                        f"Cannot process string input '{image_input[:50]}...': "
                        f"not an existing file path and not valid base64 image data: {e}"
                    )
        elif isinstance(image_input, Path):
            if image_input.exists():
                image = Image.open(image_input).convert("RGB")
            else:
                raise FileNotFoundError(f"File not found: {image_input}")
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}. Expected str, Path, or bytes.")

        return self.transform(image).unsqueeze(0)

    def predict(self, context, model_input):
        if self.model is None or not hasattr(self, "transform"):
            self.load_context(context)

        if isinstance(model_input, dict):
            if "instances" in model_input:
                image_inputs = model_input["instances"]
            elif "data" in model_input:
                image_inputs = model_input["data"]
            else:
                for key, value in model_input.items():
                    if isinstance(value, (list, str, np.ndarray, bytes)) or isinstance(value, Path):
                        image_inputs = [value] if isinstance(value, (str, Path, np.ndarray, bytes)) else value
                        break
                else:
                    raise ValueError(f"Could not extract image inputs from input: {model_input}")
        elif isinstance(model_input, (list, tuple, np.ndarray)):
            image_inputs = model_input
        else:
            image_inputs = [model_input]

        if isinstance(image_inputs, np.ndarray):
            image_inputs = image_inputs.tolist()

        image_inputs_list = []
        for item in image_inputs:
            if isinstance(item, (list, tuple)):
                image_inputs_list.extend(item)
            else:
                image_inputs_list.append(item)
        image_inputs = image_inputs_list

        predictions = []
        confidences = []
        raw_outputs = []

        timestamp = self._get_timestamp_iso()

        for image_input in image_inputs:
            try:
                image_tensor = self.preprocess_image(image_input)
                image_tensor = image_tensor.to(self.device)

                with torch.no_grad():
                    logit = self.model(image_tensor)
                    prob = torch.sigmoid(logit).item()
                    pred = 1 if prob >= self.threshold else 0

                predictions.append(int(pred))
                confidences.append(round(float(prob), 4))
                raw_outputs.append(round(float(prob), 4))

                image_identifier = "<bytes>" if isinstance(image_input, bytes) else str(image_input)
                log_entry = {
                    "timestamp": timestamp,
                    "image_path": image_identifier,
                    "prediction": int(pred),
                    "confidence": float(prob),
                    "raw_output": float(prob),
                }
                self._log_request(log_entry)

            except Exception as e:
                print(f"Error processing image {image_input}: {e}")
                predictions.append(None)
                confidences.append(None)
                raw_outputs.append(None)

        return {
            "predictions": predictions,
            "confidences": confidences,
            "raw_outputs": raw_outputs,
            "num_samples": len(image_inputs),
        }