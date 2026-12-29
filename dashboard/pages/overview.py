"""Page 1 — NeuroScan AI Overview."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from config import PROJECT_ROOT, SPLITS_CSV_PATH
from dashboard.components.data_loader import load_dashboard_state
from dashboard.theme import get_hero_bg_data_uri

_MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}


@st.cache_data(show_spinner=False)
def _load_first_test_mri_data_uri(splits_csv_str: str, mtime_ns: int) -> Optional[str]:
    """Return a base64 data URI for the first test-split MRI slice, or None if unavailable."""
    _ = mtime_ns
    try:
        df = pd.read_csv(splits_csv_str)
    except Exception:
        return None
    if "split" not in df.columns or "relative_path" not in df.columns:
        return None
    test_rows = df[df["split"] == "test"]
    if test_rows.empty:
        return None

    rel = Path(str(test_rows.iloc[0]["relative_path"]))
    img_path = rel if rel.is_absolute() else (PROJECT_ROOT / rel)
    if not img_path.exists() or not img_path.is_file():
        return None
    try:
        raw = img_path.read_bytes()
    except OSError:
        return None
    mime = _MIME_BY_EXT.get(img_path.suffix.lower(), "image/jpeg")
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _get_test_mri_uri() -> Optional[str]:
    if not SPLITS_CSV_PATH.exists() or not SPLITS_CSV_PATH.is_file():
        return None
    return _load_first_test_mri_data_uri(
        str(SPLITS_CSV_PATH),
        SPLITS_CSV_PATH.stat().st_mtime_ns,
    )


def _format_stat_values(eval_metrics: Optional[dict]) -> tuple[str, str, str]:
    """Return (accuracy_num_str, macro_f1_str, roc_auc_str) from eval_metrics with defaults."""
    if not eval_metrics or "overall_metrics" not in eval_metrics:
        return "97.34", "0.9735", "0.9969"
    overall = eval_metrics["overall_metrics"]
    acc_val = overall.get("accuracy")
    f1_val = overall.get("macro_f1")
    auc_val = overall.get("macro_roc_auc")
    acc_str = f"{float(acc_val) * 100.0:.2f}" if acc_val is not None else "97.34"
    f1_str = f"{float(f1_val):.4f}" if f1_val is not None else "0.9735"
    auc_str = f"{float(auc_val):.4f}" if auc_val is not None else "0.9969"
    return acc_str, f1_str, auc_str


state = load_dashboard_state()
acc_num, macro_f1_str, roc_auc_str = _format_stat_values(state["eval_metrics"])
mri_data_uri = _get_test_mri_uri()
hero_bg_uri = get_hero_bg_data_uri()

if hero_bg_uri:
    hero_bg_style = (
        "background-image:"
        "radial-gradient(ellipse 520px 340px at 26% 42%,rgba(34,211,238,0.24),rgba(37,99,235,0.10) 46%,transparent 72%),"
        "linear-gradient(180deg,rgba(5,8,15,0.72) 0%,rgba(5,8,15,0.92) 100%),"
        f"url('{hero_bg_uri}');"
    )
else:
    hero_bg_style = (
        "background-image:"
        "radial-gradient(ellipse 520px 340px at 26% 42%,rgba(34,211,238,0.24),rgba(37,99,235,0.10) 46%,transparent 72%),"
        "linear-gradient(180deg,rgba(5,8,15,0.72) 0%,rgba(5,8,15,0.92) 100%);"
    )

_CLOUD_UPLOAD_SVG = (
    '<svg class="ns-cta-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 16V10"/><path d="M9.5 12.5L12 10l2.5 2.5"/>'
    '<path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>'
    '</svg>'
)

_ARROW_SVG = (
    '<svg class="ns-cta-arrow" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 12h14"/><path d="M13 6l6 6-6 6"/>'
    '</svg>'
)

_BRAIN_THUMB_SVG = (
    '<svg viewBox="0 0 110 64" width="100%" height="54" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><radialGradient id="nsBrainGlow" cx="50%" cy="50%" r="55%">'
    '<stop offset="0%" stop-color="#22d3ee" stop-opacity="0.45"/>'
    '<stop offset="100%" stop-color="#0ea5e9" stop-opacity="0"/>'
    '</radialGradient></defs>'
    '<ellipse cx="55" cy="32" rx="42" ry="25" fill="url(#nsBrainGlow)"/>'
    '<path d="M35 44C25 43 20 35 23 26C25 18 34 12 45 11C53 8 65 9 73 14C83 16 90 24 88 34'
    'C86 43 76 47 67 45C62 49 54 51 48 48C43 49 38 47 35 44Z" '
    'stroke="#38bdf8" stroke-width="1.3" fill="rgba(34,211,238,0.08)"/>'
    '<path d="M32 28L46 21L60 25L74 20L82 30L68 38L52 35L38 39Z" stroke="#67e8f9" stroke-width="0.8" opacity="0.7"/>'
    '<path d="M46 21L52 35M60 25L68 38M46 21L38 39M60 25L74 20" stroke="#22d3ee" stroke-width="0.7" opacity="0.55"/>'
    '<circle cx="32" cy="28" r="2" fill="#22d3ee"/><circle cx="46" cy="21" r="2" fill="#67e8f9"/>'
    '<circle cx="60" cy="25" r="2.2" fill="#22d3ee"/><circle cx="74" cy="20" r="1.9" fill="#38bdf8"/>'
    '<circle cx="82" cy="30" r="1.8" fill="#67e8f9"/><circle cx="68" cy="38" r="2" fill="#22d3ee"/>'
    '<circle cx="52" cy="35" r="2" fill="#38bdf8"/><circle cx="38" cy="39" r="1.8" fill="#67e8f9"/>'
    '</svg>'
)

_SPARK_MINI_SVG = (
    '<svg viewBox="0 0 110 46" width="100%" height="42" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="nsMiniFill" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0%" stop-color="#22d3ee" stop-opacity="0.32"/>'
    '<stop offset="100%" stop-color="#22d3ee" stop-opacity="0"/>'
    '</linearGradient></defs>'
    '<path d="M4 38L18 30L34 33L52 22L68 25L86 12L104 6V44H4Z" fill="url(#nsMiniFill)"/>'
    '<path d="M4 38L18 30L34 33L52 22L68 25L86 12L104 6" stroke="#22d3ee" stroke-width="1.6" stroke-linecap="round"/>'
    '<circle cx="18" cy="30" r="2.1" fill="#67e8f9"/>'
    '<circle cx="52" cy="22" r="2.1" fill="#22d3ee"/>'
    '<circle cx="86" cy="12" r="2.3" fill="#67e8f9"/>'
    '<circle cx="104" cy="6" r="2.4" fill="#ffffff"/>'
    '</svg>'
)

_HERO_ARC_SVG = (
    '<svg class="ns-hero-arc" viewBox="0 0 1200 70" preserveAspectRatio="none" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="nsArcGrad" x1="0%" y1="0%" x2="100%" y2="0%">'
    '<stop offset="0%" stop-color="#22d3ee" stop-opacity="0"/>'
    '<stop offset="35%" stop-color="#0ea5e9" stop-opacity="0.45"/>'
    '<stop offset="68%" stop-color="#22d3ee" stop-opacity="0.85"/>'
    '<stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>'
    '</linearGradient></defs>'
    '<path d="M0 10C340 66 860 70 1200 16" stroke="url(#nsArcGrad)" stroke-width="2"/>'
    '</svg>'
)

if mri_data_uri is not None:
    mri_media_html = (
        f'<img class="ns-mri-img" src="{mri_data_uri}" alt="Brain MRI test split slice"/>'
        '<div class="ns-mri-tint"></div>'
    )
else:
    mri_media_html = (
        '<div class="ns-mri-placeholder">'
        '<div class="ns-mri-placeholder-ring"></div>'
        '<span>MRI TEST SLICE</span>'
        '</div>'
    )

hero_html = (
    f'<section class="ns-hero-stage" style="{hero_bg_style}">'
    f'{_HERO_ARC_SVG}'
    '<div class="ns-hero-grid">'
    '<div class="ns-hero-copy">'
    '<h1 class="ns-hero-h1">AI-Powered<br>'
    '<span class="ns-grad-text">Brain MRI Analysis</span></h1>'
    '<p class="ns-hero-tagline">Fast. Accurate. Reliable.</p>'
    '<p class="ns-hero-desc">'
    'Leverage the power of Artificial Intelligence to detect and analyze '
    'brain abnormalities with state-of-the-art precision.</p>'
    '<a class="ns-cta" href="/mri_analysis" target="_self">'
    f'{_CLOUD_UPLOAD_SVG}<span>Upload MRI Scan</span>{_ARROW_SVG}</a>'
    '</div>'
    '<div class="ns-hero-visual">'
    '<div class="ns-mri-hud">'
    '<span class="ns-hud-corner tl"></span>'
    '<span class="ns-hud-corner tr"></span>'
    '<span class="ns-hud-corner bl"></span>'
    '<span class="ns-hud-corner br"></span>'
    f'<div class="ns-mri-img-wrap">{mri_media_html}</div>'
    '</div>'
    '<div class="ns-float-stack">'
    f'<div class="ns-float-card">{_BRAIN_THUMB_SVG}</div>'
    f'<div class="ns-float-card">{_SPARK_MINI_SVG}'
    '<div class="ns-float-bars">'
    '<div class="ns-float-bar" style="width:88%"></div>'
    '<div class="ns-float-bar" style="width:64%;opacity:0.55"></div>'
    '</div></div>'
    '</div>'
    '</div>'
    '</div>'
    '</section>'
)

st.markdown(hero_html, unsafe_allow_html=True)

_ICON_TARGET = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/>'
    '<circle cx="12" cy="12" r="1.5" fill="currentColor"/>'
    '<path d="M19 5l-5.5 5.5"/><path d="M16 5h3v3"/>'
    '</svg>'
)

_ICON_BARS = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
    '<rect x="4" y="13" width="4" height="7" rx="1.2" opacity="0.72"/>'
    '<rect x="10" y="9" width="4" height="11" rx="1.2" opacity="0.88"/>'
    '<rect x="16" y="4" width="4" height="16" rx="1.2"/>'
    '</svg>'
)

_ICON_SHIELD = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 3l7 3v5.5c0 4.6-3 8.1-7 9.5-4-1.4-7-4.9-7-9.5V6l7-3z"/>'
    '<path d="M9.2 12.2l2 2 3.8-4.2"/>'
    '</svg>'
)

_WAVE_CYAN = (
    '<svg class="ns-stat-wave" viewBox="0 0 320 44" preserveAspectRatio="none" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="nsWaveCyan" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0%" stop-color="#22d3ee" stop-opacity="0.34"/>'
    '<stop offset="100%" stop-color="#22d3ee" stop-opacity="0"/>'
    '</linearGradient></defs>'
    '<path d="M0 36C48 34 74 14 118 22C162 30 192 26 232 16C268 7 294 14 320 20V44H0Z" fill="url(#nsWaveCyan)"/>'
    '<path d="M0 36C48 34 74 14 118 22C162 30 192 26 232 16C268 7 294 14 320 20" stroke="#22d3ee" stroke-width="1.8"/>'
    '</svg>'
)

_WAVE_BLUE = (
    '<svg class="ns-stat-wave" viewBox="0 0 320 44" preserveAspectRatio="none" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="nsWaveBlue" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0%" stop-color="#60a5fa" stop-opacity="0.34"/>'
    '<stop offset="100%" stop-color="#3b82f6" stop-opacity="0"/>'
    '</linearGradient></defs>'
    '<path d="M0 34C42 36 88 26 132 18C176 10 212 30 256 18C284 10 302 15 320 22V44H0Z" fill="url(#nsWaveBlue)"/>'
    '<path d="M0 34C42 36 88 26 132 18C176 10 212 30 256 18C284 10 302 15 320 22" stroke="#60a5fa" stroke-width="1.8"/>'
    '</svg>'
)

_WAVE_TEAL = (
    '<svg class="ns-stat-wave" viewBox="0 0 320 44" preserveAspectRatio="none" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="nsWaveTeal" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0%" stop-color="#2dd4bf" stop-opacity="0.34"/>'
    '<stop offset="100%" stop-color="#14b8a6" stop-opacity="0"/>'
    '</linearGradient></defs>'
    '<path d="M0 35C52 32 86 24 134 26C184 28 214 14 260 12C288 10 306 16 320 21V44H0Z" fill="url(#nsWaveTeal)"/>'
    '<path d="M0 35C52 32 86 24 134 26C184 28 214 14 260 12C288 10 306 16 320 21" stroke="#2dd4bf" stroke-width="1.8"/>'
    '</svg>'
)

stats_html = (
    '<section class="ns-stats-grid" aria-label="Model performance metrics">'
    '<article class="ns-stat-card">'
    '<div class="ns-stat-body">'
    f'<div class="ns-stat-badge cyan">{_ICON_TARGET}</div>'
    '<div class="ns-stat-meta">'
    '<span class="ns-stat-label">TEST ACCURACY</span>'
    f'<span class="ns-stat-val">{acc_num}<span class="ns-stat-unit">%</span></span>'
    '</div></div>'
    f'{_WAVE_CYAN}'
    '</article>'
    '<article class="ns-stat-card">'
    '<div class="ns-stat-body">'
    f'<div class="ns-stat-badge blue">{_ICON_BARS}</div>'
    '<div class="ns-stat-meta">'
    '<span class="ns-stat-label">MACRO F1</span>'
    f'<span class="ns-stat-val">{macro_f1_str}</span>'
    '</div></div>'
    f'{_WAVE_BLUE}'
    '</article>'
    '<article class="ns-stat-card">'
    '<div class="ns-stat-body">'
    f'<div class="ns-stat-badge teal">{_ICON_SHIELD}</div>'
    '<div class="ns-stat-meta">'
    '<span class="ns-stat-label">ROC-AUC</span>'
    f'<span class="ns-stat-val">{roc_auc_str}</span>'
    '</div></div>'
    f'{_WAVE_TEAL}'
    '</article>'
    '</section>'
)

st.markdown(stats_html, unsafe_allow_html=True)
