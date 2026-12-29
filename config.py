"""Central configuration for NeuroScan AI.

All paths are anchored to PROJECT_ROOT using pathlib so the platform runs
portably on Windows and stores caches, temporary files, datasets, models,
and outputs strictly inside the project directory on D:.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

# Project root directory (D:\project\NeuroScan-AI or wherever the repo resides)
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Local cache & temporary directories (kept inside PROJECT_ROOT, off C:)
CACHE_DIR: Path = PROJECT_ROOT / ".cache"
PIP_CACHE_DIR: Path = CACHE_DIR / "pip"
TORCH_CACHE_DIR: Path = CACHE_DIR / "torch"
MPL_CACHE_DIR: Path = CACHE_DIR / "matplotlib"
TMP_DIR: Path = PROJECT_ROOT / ".tmp"

# Data directories
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SPLITS_CSV_PATH: Path = PROCESSED_DATA_DIR / "splits.csv"
DEDUP_REPORT_CSV_PATH: Path = PROCESSED_DATA_DIR / "duplicates_report.csv"

# Model & checkpoint directories
MODELS_DIR: Path = PROJECT_ROOT / "models"
CHECKPOINTS_DIR: Path = MODELS_DIR / "checkpoints"
BEST_MODEL_PATH: Path = CHECKPOINTS_DIR / "best_model.pt"
LAST_CHECKPOINT_PATH: Path = CHECKPOINTS_DIR / "last_checkpoint.pt"

# Output directories
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
GRAPHS_DIR: Path = OUTPUTS_DIR / "graphs"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
LOGS_DIR: Path = OUTPUTS_DIR / "logs"

# Standard output artifacts
DATASET_REPORT_JSON: Path = REPORTS_DIR / "dataset_report.json"
DATASET_SAMPLES_GRID: Path = GRAPHS_DIR / "dataset_samples.png"
DATASET_CLASS_DIST_PNG: Path = GRAPHS_DIR / "dataset_class_distribution.png"

TRAINING_HISTORY_JSON: Path = METRICS_DIR / "training_history.json"
TRAINING_HISTORY_CSV: Path = METRICS_DIR / "training_history.csv"
TRAINING_CURVES_PNG: Path = GRAPHS_DIR / "training_curves.png"

EVALUATION_METRICS_JSON: Path = METRICS_DIR / "evaluation_metrics.json"
PER_CLASS_METRICS_CSV: Path = METRICS_DIR / "per_class_metrics.csv"
CONFUSION_MATRIX_CSV: Path = METRICS_DIR / "confusion_matrix.csv"
ROC_DATA_JSON: Path = METRICS_DIR / "roc_curves.json"
CONFUSION_MATRIX_PNG: Path = GRAPHS_DIR / "confusion_matrix.png"
ROC_CURVES_PNG: Path = GRAPHS_DIR / "roc_curves.png"
PER_CLASS_METRICS_PNG: Path = GRAPHS_DIR / "per_class_metrics.png"

# Canonical 4-class definitions
CLASS_NAMES: Tuple[str, ...] = ("glioma", "meningioma", "pituitary", "notumor")
CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary",
    "notumor": "No Tumor",
}
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES: int = len(CLASS_NAMES)

# Folder alias normalization so raw Kaggle folders map consistently
CLASS_FOLDER_ALIASES: Dict[str, str] = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "no tumor": "notumor",
    "normal": "notumor",
}

ALLOWED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")

# ImageNet normalization statistics for pretrained MobileNetV3-Small / ResNet18
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Dataset metadata (Kaggle: masoudnickparvar/brain-tumor-mri-dataset)
DATASET_INFO: Dict[str, str] = {
    "name": "Brain Tumor MRI Dataset",
    "author": "Masoud Nickparvar",
    "url": "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
    "license": "CC0: Public Domain (verify on Kaggle dataset page before redistribution)",
    "description": (
        "Four-class Brain MRI dataset combining Figshare, SARTAJ, and Br35H sources "
        "into Training and Testing folders covering Glioma, Meningioma, Pituitary, and No Tumor."
    ),
}

MEDICAL_DISCLAIMER: str = (
    "This tool is intended for educational and research purposes only. "
    "It is not a substitute for professional medical diagnosis or clinical evaluation."
)


@dataclass(frozen=True)
class TrainingConfig:
    """Hardware-conscious default hyperparameters for CPU-only training."""

    architecture: str = "mobilenet_v3_small"
    image_size: int = 224
    batch_size: int = 8
    num_workers: int = 0  # Required on Windows for stability and low RAM usage
    pin_memory: bool = False
    epochs: int = 15
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    min_delta: float = 1e-4
    dropout: float = 0.2
    freeze_backbone_epochs: int = 2
    pretrained: bool = True
    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    supported_architectures: Tuple[str, ...] = field(
        default=("mobilenet_v3_small", "resnet18")
    )


DEFAULT_TRAINING_CONFIG = TrainingConfig()


def ensure_project_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        CACHE_DIR,
        PIP_CACHE_DIR,
        TORCH_CACHE_DIR,
        MPL_CACHE_DIR,
        TMP_DIR,
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        CHECKPOINTS_DIR,
        OUTPUTS_DIR,
        METRICS_DIR,
        GRAPHS_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def configure_runtime_environment() -> None:
    """Direct ML framework caches and temp directories into PROJECT_ROOT."""
    ensure_project_directories()
    os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
    os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
    os.environ.setdefault("PIP_CACHE_DIR", str(PIP_CACHE_DIR))
    os.environ.setdefault("TMP", str(TMP_DIR))
    os.environ.setdefault("TEMP", str(TMP_DIR))
    # Prevent excessive thread oversubscription on 6-core Ryzen 5 5625U / 8 GB RAM
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")


configure_runtime_environment()
