"""Reusable CPU-optimized inference engine for NeuroScan AI."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from PIL import Image

from config import (
    BEST_MODEL_PATH,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    DEFAULT_TRAINING_CONFIG,
)
from models.architecture import build_model
from training.transforms import ImageSource, get_eval_transforms, load_rgb_image
from utils.reproducibility import get_cpu_device

MODEL_LOCK = threading.RLock()


class MissingCheckpointError(FileNotFoundError):
    """Raised when the trained model checkpoint is missing or unreadable."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output from MRIPredictor."""

    predicted_class: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    display_probabilities: Dict[str, float]
    inference_time_ms: float
    original_size: Tuple[int, int]
    model_input_size: int
    architecture: str
    checkpoint_epoch: int


class MRIPredictor:
    """Loads a trained NeuroScan AI checkpoint once and runs validated CPU inference."""

    def __init__(self, checkpoint_path: Path = BEST_MODEL_PATH) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists() or not self.checkpoint_path.is_file():
            raise MissingCheckpointError(
                f"Trained checkpoint not found at '{self.checkpoint_path}'. "
                "Please train the model first with 'python training/train.py'."
            )

        self.device = get_cpu_device()
        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        except Exception as exc:
            raise MissingCheckpointError(
                f"Failed to load checkpoint '{self.checkpoint_path}': {exc}"
            ) from exc

        if "model_state_dict" not in ckpt:
            raise MissingCheckpointError(
                f"Checkpoint '{self.checkpoint_path}' does not contain 'model_state_dict'."
            )

        self.architecture: str = str(
            ckpt.get("architecture", DEFAULT_TRAINING_CONFIG.architecture)
        )
        self.image_size: int = int(
            ckpt.get("image_size", DEFAULT_TRAINING_CONFIG.image_size)
        )
        self.dropout: float = float(ckpt.get("dropout", DEFAULT_TRAINING_CONFIG.dropout))
        self.class_names: Tuple[str, ...] = tuple(ckpt.get("class_names", CLASS_NAMES))
        self.checkpoint_epoch: int = int(ckpt.get("epoch", 0))

        self.model = build_model(
            architecture=self.architecture,
            num_classes=len(self.class_names),
            pretrained=False,
            dropout=self.dropout,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(True)

        self.transform = get_eval_transforms(image_size=self.image_size)

    def preprocess(self, source: ImageSource, filename: Optional[str] = None) -> tuple[Image.Image, torch.Tensor]:
        """Validate, load as RGB, and convert an MRI image into a normalized 4D tensor."""
        rgb_image = load_rgb_image(source, filename=filename)
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
        return rgb_image, tensor

    def predict(self, source: ImageSource, filename: Optional[str] = None) -> PredictionResult:
        """Run CPU inference on an uploaded or local MRI image."""
        rgb_image, input_tensor = self.preprocess(source, filename=filename)
        orig_size = (rgb_image.width, rgb_image.height)

        self.model.eval()
        with MODEL_LOCK:
            start = time.perf_counter()
            with torch.inference_mode():
                logits = self.model(input_tensor)
                probs_tensor = torch.softmax(logits, dim=1).squeeze(0)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

        probs_list = [float(p) for p in probs_tensor.cpu().tolist()]
        probabilities = {
            cls_name: prob for cls_name, prob in zip(self.class_names, probs_list)
        }
        display_probabilities = {
            CLASS_DISPLAY_NAMES.get(cls_name, cls_name): prob
            for cls_name, prob in probabilities.items()
        }

        best_idx = int(torch.argmax(probs_tensor).item())
        predicted_class = self.class_names[best_idx]
        predicted_label = CLASS_DISPLAY_NAMES.get(predicted_class, predicted_class)
        confidence = probabilities[predicted_class]

        return PredictionResult(
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            confidence=confidence,
            probabilities=probabilities,
            display_probabilities=display_probabilities,
            inference_time_ms=round(elapsed_ms, 2),
            original_size=orig_size,
            model_input_size=self.image_size,
            architecture=self.architecture,
            checkpoint_epoch=self.checkpoint_epoch,
        )
