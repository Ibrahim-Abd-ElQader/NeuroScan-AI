"""Tests for NeuroScan AI dashboard data loaders, charts, and end-to-end inference + Grad-CAM."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from config import (
    BEST_MODEL_PATH,
    CLASS_NAMES,
    EVALUATION_METRICS_JSON,
    PROJECT_ROOT,
    ROC_DATA_JSON,
    SPLITS_CSV_PATH,
    TRAINING_HISTORY_JSON,
)
from dashboard.components.data_loader import get_predictor, load_dashboard_state
from explainability.gradcam import GradCAM
from utils.visualization import (
    plotly_confusion_matrix,
    plotly_per_class_bar,
    plotly_probability_chart,
    plotly_roc_curves,
    plotly_training_curves,
)


def test_dashboard_pages_and_entrypoint_parse_cleanly():
    files = [
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "dashboard" / "theme.py",
        PROJECT_ROOT / "dashboard" / "pages" / "overview.py",
        PROJECT_ROOT / "dashboard" / "pages" / "mri_analysis.py",
        PROJECT_ROOT / "dashboard" / "pages" / "explainable_ai.py",
        PROJECT_ROOT / "dashboard" / "pages" / "model_performance.py",
        PROJECT_ROOT / "dashboard" / "pages" / "dataset_explorer.py",
        PROJECT_ROOT / "dashboard" / "pages" / "about.py",
    ]
    for path in files:
        assert path.exists(), f"Missing dashboard file: {path}"
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_load_dashboard_state_structure():
    state = load_dashboard_state()
    expected_keys = {
        "checkpoint_exists",
        "dataset_report",
        "eval_metrics",
        "training_history",
        "roc_data",
        "per_class_df",
        "splits_df",
    }
    assert expected_keys.issubset(state.keys())
    assert isinstance(state["checkpoint_exists"], bool)


def test_plotly_chart_builders_return_valid_figures():
    probs = {c: 0.25 for c in CLASS_NAMES}
    fig_prob = plotly_probability_chart(probs)
    assert isinstance(fig_prob, go.Figure)
    assert len(fig_prob.data) == 1

    cm = [[10, 1, 0, 0], [0, 9, 1, 0], [0, 0, 11, 0], [1, 0, 0, 9]]
    labels = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]
    fig_cm = plotly_confusion_matrix(cm, labels)
    assert isinstance(fig_cm, go.Figure)

    roc_mock = {
        "per_class": {
            c: {"display_name": lbl, "fpr": [0.0, 0.5, 1.0], "tpr": [0.0, 0.8, 1.0], "auc": 0.9}
            for c, lbl in zip(CLASS_NAMES, labels)
        }
    }
    fig_roc = plotly_roc_curves(roc_mock)
    assert isinstance(fig_roc, go.Figure)
    assert len(fig_roc.data) == 5

    history_mock = [
        {"epoch": 1, "train_acc": 0.7, "val_acc": 0.75, "train_loss": 0.8, "val_loss": 0.7},
        {"epoch": 2, "train_acc": 0.85, "val_acc": 0.88, "train_loss": 0.4, "val_loss": 0.35},
    ]
    fig_hist = plotly_training_curves(history_mock)
    assert isinstance(fig_hist, go.Figure)
    assert len(fig_hist.data) == 4

    per_class_mock = [
        {
            "display_name": lbl,
            "precision": 0.9,
            "recall_sensitivity": 0.9,
            "specificity": 0.95,
            "f1_score": 0.9,
        }
        for lbl in labels
    ]
    fig_bar = plotly_per_class_bar(per_class_mock)
    assert isinstance(fig_bar, go.Figure)
    assert len(fig_bar.data) == 4


def test_real_checkpoint_end_to_end_prediction_and_gradcam():
    if not BEST_MODEL_PATH.exists() or not SPLITS_CSV_PATH.exists():
        pytest.skip("Trained checkpoint or splits.csv not present in this checkout.")

    predictor = get_predictor()
    assert predictor is not None

    df = pd.read_csv(SPLITS_CSV_PATH)
    test_row = df[df["split"] == "test"].iloc[0]
    img_path = PROJECT_ROOT / str(test_row["relative_path"])
    assert img_path.exists()

    img_bytes = img_path.read_bytes()
    pred = predictor.predict(img_bytes, filename=img_path.name)
    assert pred.predicted_class in CLASS_NAMES
    assert pytest.approx(sum(pred.probabilities.values()), abs=1e-4) == 1.0

    orig_rgb, input_tensor = predictor.preprocess(img_bytes, filename=img_path.name)
    gradcam = GradCAM(model=predictor.model, architecture=predictor.architecture)
    cam_res = gradcam.generate(
        input_tensor=input_tensor,
        original_image=orig_rgb,
        class_names=predictor.class_names,
    )
    assert cam_res.overlay_image.size == orig_rgb.size
    assert cam_res.heatmap_image.size == orig_rgb.size
    assert EVALUATION_METRICS_JSON.exists()
    assert ROC_DATA_JSON.exists()
    assert TRAINING_HISTORY_JSON.exists()
