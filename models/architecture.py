"""Deep learning model architectures for 4-class Brain MRI classification."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
)

from config import NUM_CLASSES


def build_model(
    architecture: str = "mobilenet_v3_small",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Build a 4-class classification model optimized for CPU-only execution.

    Supported architectures:
    - 'mobilenet_v3_small' (default, lightweight, ~2.5M params)
    - 'resnet18' (optional baseline comparison)
    """
    arch = architecture.lower().strip()
    if arch == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[0].in_features
        hidden_features = model.classifier[0].out_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(hidden_features, num_classes),
        )
        return model

    if arch == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported architecture '{architecture}'. Choose 'mobilenet_v3_small' or 'resnet18'."
    )


def get_gradcam_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Return the final convolutional feature layer appropriate for Grad-CAM."""
    arch = architecture.lower().strip()
    if arch == "mobilenet_v3_small":
        # Last convolutional block before adaptive average pooling
        return model.features[-1]
    if arch == "resnet18":
        # Last residual stage before global average pooling
        return model.layer4[-1]
    raise ValueError(f"Grad-CAM target layer not defined for '{architecture}'.")


def set_backbone_trainable(model: nn.Module, architecture: str, trainable: bool) -> None:
    """Freeze or unfreeze backbone feature extractor weights for staged fine-tuning."""
    arch = architecture.lower().strip()
    if arch == "mobilenet_v3_small":
        for param in model.features.parameters():
            param.requires_grad = trainable
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif arch == "resnet18":
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = trainable
            else:
                param.requires_grad = True
    else:
        raise ValueError(f"Unsupported architecture '{architecture}'.")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_parameters, trainable_parameters)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_architecture_summary(model: nn.Module, architecture: str) -> dict[str, object]:
    """Return structural summary metadata for display and reporting."""
    total_params, trainable_params = count_parameters(model)
    target_layer = get_gradcam_target_layer(model, architecture)
    return {
        "architecture": architecture,
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "gradcam_target_layer": type(target_layer).__name__,
    }
