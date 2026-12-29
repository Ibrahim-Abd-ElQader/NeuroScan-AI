"""Cached data and model loading helpers for the NeuroScan AI Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from config import (
    BEST_MODEL_PATH,
    DATASET_REPORT_JSON,
    EVALUATION_METRICS_JSON,
    PER_CLASS_METRICS_CSV,
    ROC_DATA_JSON,
    SPLITS_CSV_PATH,
    TRAINING_HISTORY_JSON,
)
from inference.predictor import MissingCheckpointError, MRIPredictor


@st.cache_resource(max_entries=2, show_spinner="Loading NeuroScan AI model onto CPU...")
def _load_predictor_cached(checkpoint_path_str: str, mtime_ns: int) -> MRIPredictor:
    _ = mtime_ns  # Cache invalidation key when checkpoint file is updated
    return MRIPredictor(checkpoint_path=Path(checkpoint_path_str))


def get_predictor(checkpoint_path: Path = BEST_MODEL_PATH) -> Optional[MRIPredictor]:
    """Return cached MRIPredictor if checkpoint exists, otherwise None."""
    path = Path(checkpoint_path)
    if not path.exists() or not path.is_file():
        return None
    try:
        mtime_ns = path.stat().st_mtime_ns
        return _load_predictor_cached(str(path), mtime_ns)
    except MissingCheckpointError:
        return None


@st.cache_data(show_spinner=False)
def _read_json_cached(path_str: str, mtime_ns: int) -> Any:
    _ = mtime_ns
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_if_exists(path: Path) -> Optional[Any]:
    """Load a JSON artifact with file-modification-aware Streamlit caching."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    return _read_json_cached(str(p), p.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_str: str, mtime_ns: int) -> pd.DataFrame:
    _ = mtime_ns
    return pd.read_csv(path_str)


def load_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    """Load a CSV artifact with file-modification-aware Streamlit caching."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    return _read_csv_cached(str(p), p.stat().st_mtime_ns)


def load_dashboard_state() -> dict[str, Any]:
    """Collect availability and cached artifacts for status banners and overview metrics."""
    checkpoint_exists = BEST_MODEL_PATH.exists()
    dataset_report = load_json_if_exists(DATASET_REPORT_JSON)
    eval_metrics = load_json_if_exists(EVALUATION_METRICS_JSON)
    training_history = load_json_if_exists(TRAINING_HISTORY_JSON)
    roc_data = load_json_if_exists(ROC_DATA_JSON)
    per_class_df = load_csv_if_exists(PER_CLASS_METRICS_CSV)
    splits_df = load_csv_if_exists(SPLITS_CSV_PATH)

    return {
        "checkpoint_exists": checkpoint_exists,
        "dataset_report": dataset_report,
        "eval_metrics": eval_metrics,
        "training_history": training_history,
        "roc_data": roc_data,
        "per_class_df": per_class_df,
        "splits_df": splits_df,
    }
