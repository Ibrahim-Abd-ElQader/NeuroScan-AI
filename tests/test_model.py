"""Tests for NeuroScan AI model architectures on CPU."""

from __future__ import annotations

import pytest
import torch

from config import NUM_CLASSES
from models.architecture import (
    build_model,
    count_parameters,
    get_gradcam_target_layer,
    set_backbone_trainable,
)


@pytest.mark.parametrize("arch", ["mobilenet_v3_small", "resnet18"])
@pytest.mark.parametrize("img_size", [160, 224])
def test_model_initialization_and_output_dimensions(arch: str, img_size: int):
    model = build_model(architecture=arch, num_classes=NUM_CLASSES, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, img_size, img_size)
    with torch.inference_mode():
        out = model(x)
    assert out.device.type == "cpu"
    assert out.shape == (2, NUM_CLASSES)


def test_backbone_freeze_unfreeze_and_gradcam_layer():
    model = build_model(architecture="mobilenet_v3_small", num_classes=NUM_CLASSES, pretrained=False)
    total_before, trainable_before = count_parameters(model)
    assert total_before == trainable_before

    set_backbone_trainable(model, "mobilenet_v3_small", trainable=False)
    _, trainable_frozen = count_parameters(model)
    assert 0 < trainable_frozen < total_before

    set_backbone_trainable(model, "mobilenet_v3_small", trainable=True)
    _, trainable_unfrozen = count_parameters(model)
    assert trainable_unfrozen == total_before

    layer = get_gradcam_target_layer(model, "mobilenet_v3_small")
    assert layer is not None


def test_invalid_architecture_raises():
    with pytest.raises(ValueError):
        build_model(architecture="unknown_net", pretrained=False)
