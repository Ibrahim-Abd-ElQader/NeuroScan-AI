"""Main Streamlit entry point for NeuroScan AI."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

import config  # noqa: F401, E402  (configures project-local caches and temp dirs)
from dashboard.theme import inject_theme

st.set_page_config(
    page_title="NeuroScan AI",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_theme()

for _key in ("mri_image_bytes", "mri_image_name", "last_prediction"):
    st.session_state.setdefault(_key, None)

PAGE_SPECS = [
    ("dashboard/pages/overview.py", "Overview", ":material/neurology:", "overview"),
    ("dashboard/pages/mri_analysis.py", "MRI Analysis", ":material/radiology:", "mri_analysis"),
    ("dashboard/pages/explainable_ai.py", "Explainable AI", ":material/psychology:", "explainable_ai"),
    ("dashboard/pages/model_performance.py", "Performance", ":material/monitoring:", "model_performance"),
    ("dashboard/pages/dataset_explorer.py", "Dataset", ":material/dataset:", "dataset_explorer"),
    ("dashboard/pages/about.py", "About", ":material/info:", "about"),
]

nav_items = [
    (
        st.Page(path, title=label, icon=icon, url_path=slug, default=(index == 0)),
        label,
        icon,
        slug,
    )
    for index, (path, label, icon, slug) in enumerate(PAGE_SPECS)
]

nav = st.navigation([item[0] for item in nav_items], position="hidden")

_BRAIN_GLYPH_SVG = (
    '<svg class="ns-brand-glyph" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="nsBrainGrad" x1="4" y1="6" x2="36" y2="34" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#22d3ee"/><stop offset="100%" stop-color="#3b82f6"/>'
    '</linearGradient></defs>'
    '<path d="M19.2 7.5C15.8 6.5 12.2 8.2 11.4 11.4C8.4 12.1 6.5 15 7.2 18.2C5.7 20.5 6.4 23.9 8.9 25.4'
    'C8.9 28.6 11.5 31.3 14.8 31.5C16.2 32.8 18.2 33 19.2 32.2V7.5Z" '
    'stroke="url(#nsBrainGrad)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M20.8 7.5C24.2 6.5 27.8 8.2 28.6 11.4C31.6 12.1 33.5 15 32.8 18.2C34.3 20.5 33.6 23.9 31.1 25.4'
    'C31.1 28.6 28.5 31.3 25.2 31.5C23.8 32.8 21.8 33 20.8 32.2V7.5Z" '
    'stroke="url(#nsBrainGrad)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M14 13.5C15.5 13.5 16.5 14.8 16.5 16.5M12 19.5C14 19.5 15.5 20.8 15.5 22.8'
    'M13.5 26.5C15.2 26.5 16.4 25.6 17 24.4" stroke="#67e8f9" stroke-width="1.4" stroke-linecap="round"/>'
    '<path d="M26 13.5C24.5 13.5 23.5 14.8 23.5 16.5M28 19.5C26 19.5 24.5 20.8 24.5 22.8'
    'M26.5 26.5C24.8 26.5 23.6 25.6 23 24.4" stroke="#60a5fa" stroke-width="1.4" stroke-linecap="round"/>'
    '<circle cx="14" cy="13.5" r="1.3" fill="#22d3ee"/><circle cx="26" cy="13.5" r="1.3" fill="#60a5fa"/>'
    '<circle cx="12" cy="19.5" r="1.3" fill="#22d3ee"/><circle cx="28" cy="19.5" r="1.3" fill="#60a5fa"/>'
    '</svg>'
)

st.markdown(
    '<header class="ns-sticky-header">'
    '<div class="ns-header-left">'
    '<a href="/" target="_self" class="ns-brand-wrap">'
    f'{_BRAIN_GLYPH_SVG}'
    '<span class="ns-brand-text"><span class="ns-brand-main">NeuroScan</span> '
    '<span class="ns-brand-ai">AI</span></span>'
    '</a>'
    '<span class="ns-header-divider"></span>'
    '<span class="ns-header-tagline">Smarter Analysis. Healthier Tomorrow.</span>'
    '</div>'
    '</header>',
    unsafe_allow_html=True,
)

with st.grid(6, min_column_width=120, gap=12, vertical_alignment="center", key="ns_nav_bar"):
    for page_obj, label, icon, slug in nav_items:
        item_key = "ns_nav_active" if nav == page_obj else f"ns_nav_item_{slug}"
        with st.container(key=item_key):
            st.page_link(page_obj, label=label, icon=icon, width="stretch")

nav.run()
