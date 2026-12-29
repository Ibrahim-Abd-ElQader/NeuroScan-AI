"""Tests for NeuroScan AI Grad-CAM explainability."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from config import CLASS_NAMES, NUM_CLASSES
from explainability.gradcam import GradCAM
from models.architecture import build_model
from training.transforms import get_eval_transforms


@pytest.mark.parametrize("arch", ["mobilenet_v3_small", "resnet18"])
def test_gradcam_generation_cpu(arch: str):
    model = build_model(architecture=arch, num_classes=NUM_CLASSES, pretrained=False)
    model.eval()

    orig_img = Image.fromarray(
        np.random.default_rng(12).integers(0, 255, size=(192, 240, 3), dtype=np.uint8),
        mode="RGB",
    )
    input_tensor = get_eval_transforms(image_size=160)(orig_img).unsqueeze(0)

    gradcam = GradCAM(model=model, architecture=arch)
    result = gradcam.generate(
        input_tensor=input_tensor,
        original_image=orig_img,
        class_names=CLASS_NAMES,
    )

    assert result.heatmap_image.size == orig_img.size
    assert result.overlay_image.size == orig_img.size
    assert result.heatmap_image.mode == "RGB"
    assert result.overlay_image.mode == "RGB"
    assert result.cam_array.shape == (orig_img.height, orig_img.width)
    assert float(result.cam_array.min()) >= 0.0
    assert float(result.cam_array.max()) <= 1.0 + 1e-6
    assert result.target_class in CLASS_NAMES
    assert pytest.approx(sum(result.probabilities.values()), abs=1e-4) == 1.0
    assert len(result.explanation_text) > 20
