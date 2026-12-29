"""English-only string table for the NeuroScan AI dashboard."""

from __future__ import annotations

DEFAULT_LANG = "en"

TEXTS: dict[str, str] = {
    "app_title": "NeuroScan AI",
    "tagline": "Smarter Analysis. Healthier Tomorrow.",
    "nav_overview": "Overview",
    "nav_mri": "MRI Analysis",
    "nav_xai": "Explainable AI",
    "nav_perf": "Performance",
    "nav_data": "Dataset",
    "nav_about": "About",
    "cta_upload_scan": "Upload MRI Scan",
    "stat_test_accuracy": "Test Accuracy",
    "stat_macro_f1": "Macro F1",
    "stat_roc_auc": "ROC-AUC",
}


def get_lang() -> str:
    """Return the active UI language (English only)."""
    return DEFAULT_LANG


def set_lang(_lang: str) -> None:
    """No-op: NeuroScan AI dashboard is English only."""


def t(key: str) -> str:
    """Look up an English UI string by key."""
    return TEXTS.get(key, key)


def is_rtl() -> bool:
    """Always False for the English-only interface."""
    return False
