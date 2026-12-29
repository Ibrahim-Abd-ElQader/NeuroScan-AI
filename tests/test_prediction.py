"""Tests for NeuroScan AI inference engine and checkpoint handling."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from config import CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES
from inference.predictor import MissingCheckpointError, MRIPredictor
from models.architecture import build_model
from training.transforms import InvalidImageError


@pytest.fixture()
def dummy_checkpoint(tmp_path: Path) -> Path:
    model = build_model("mobilenet_v3_small", num_classes=NUM_CLASSES, pretrained=False)
    ckpt_path = tmp_path / "best_model.pt"
    torch.save(
        {
            "epoch": 3,
            "architecture": "mobilenet_v3_small",
            "image_size": 160,
            "num_classes": NUM_CLASSES,
            "class_names": list(CLASS_NAMES),
            "class_to_idx": dict(CLASS_TO_IDX),
            "dropout": 0.2,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    return ckpt_path


def _make_sample_png_bytes() -> bytes:
    arr = np.random.default_rng(7).integers(0, 255, size=(180, 180, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_missing_checkpoint_raises(tmp_path: Path):
    with pytest.raises(MissingCheckpointError):
        MRIPredictor(checkpoint_path=tmp_path / "does_not_exist.pt")


def test_prediction_pipeline_and_probability_normalization(dummy_checkpoint: Path):
    predictor = MRIPredictor(checkpoint_path=dummy_checkpoint)
    assert predictor.device.type == "cpu"
    assert predictor.checkpoint_epoch == 3

    png_bytes = _make_sample_png_bytes()
    result = predictor.predict(png_bytes, filename="brain_slice.png")

    assert result.predicted_class in CLASS_NAMES
    assert 0.0 <= result.confidence <= 1.0
    assert result.original_size == (180, 180)
    assert result.model_input_size == 160
    assert result.inference_time_ms >= 0.0

    prob_sum = sum(result.probabilities.values())
    assert pytest.approx(prob_sum, abs=1e-4) == 1.0
    assert all(0.0 <= p <= 1.0 for p in result.probabilities.values())


def test_prediction_rejects_invalid_extension_and_corrupted_bytes(dummy_checkpoint: Path):
    predictor = MRIPredictor(checkpoint_path=dummy_checkpoint)

    with pytest.raises(InvalidImageError):
        predictor.predict(_make_sample_png_bytes(), filename="report.pdf")

    with pytest.raises(InvalidImageError):
        predictor.predict(b"corrupted-jpeg-payload", filename="broken.jpg")
