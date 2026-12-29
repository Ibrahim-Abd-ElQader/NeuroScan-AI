"""Page 3 — Explainable AI with Real Grad-CAM Visualizations."""

from __future__ import annotations

import streamlit as st

from config import CLASS_DISPLAY_NAMES, CLASS_NAMES
from dashboard.components.data_loader import get_predictor
from dashboard.components.ui_blocks import (
    render_medical_disclaimer,
    render_missing_training_notice,
)
from explainability.gradcam import GradCAM
from training.transforms import InvalidImageError

st.caption(
    "Inspect gradient-weighted class activation heatmaps extracted from the final convolutional "
    "layer of the trained NeuroScan AI model."
)
render_medical_disclaimer()

predictor = get_predictor()
if predictor is None:
    render_missing_training_notice("Grad-CAM explainability")
    st.stop()

uploaded_xai = st.file_uploader(
    "Upload a Brain MRI image (or reuse the scan from MRI analysis)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    key="xai_file_uploader",
)

if uploaded_xai is not None:
    raw_bytes = uploaded_xai.getvalue()
    if raw_bytes != st.session_state.mri_image_bytes:
        st.session_state.mri_image_bytes = raw_bytes
        st.session_state.mri_image_name = uploaded_xai.name
        st.session_state.last_prediction = None

image_bytes = st.session_state.mri_image_bytes
image_name = st.session_state.mri_image_name

if image_bytes is None:
    st.info(
        "No MRI scan loaded yet. Upload an image above or classify one on the **MRI analysis** page first.",
        icon=":material/info:",
    )
    st.stop()

clean_filename = image_name.split(" (true:")[0] if image_name else "upload.png"

try:
    orig_rgb, input_tensor = predictor.preprocess(image_bytes, filename=clean_filename)
except InvalidImageError as exc:
    st.error(f"Invalid MRI image: {exc}", icon=":material/error:")
    st.stop()

ctrl_col1, ctrl_col2 = st.columns([2, 1])
with ctrl_col1:
    target_choice = st.segmented_control(
        "Target class to explain",
        options=["auto"] + list(CLASS_NAMES),
        default="auto",
        format_func=lambda opt: "Predicted class (auto)" if opt == "auto" else CLASS_DISPLAY_NAMES[opt],
        key="gradcam_target_choice",
    )
with ctrl_col2:
    overlay_alpha = st.slider(
        "Heatmap overlay opacity",
        min_value=0.20,
        max_value=0.75,
        value=0.45,
        step=0.05,
        key="gradcam_alpha",
    )

target_idx = None if target_choice in (None, "auto") else CLASS_NAMES.index(target_choice)

try:
    gradcam = GradCAM(model=predictor.model, architecture=predictor.architecture)
    cam_result = gradcam.generate(
        input_tensor=input_tensor,
        original_image=orig_rgb,
        target_class_idx=target_idx,
        class_names=predictor.class_names,
        alpha=overlay_alpha,
    )
except Exception as exc:
    st.error(f"Grad-CAM generation failed: {exc}", icon=":material/error:")
    st.stop()

# Top summary KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Explained class", cam_result.target_label, border=True, height="stretch")
k2.metric("Class confidence", f"{cam_result.target_probability * 100:.2f}%", border=True, height="stretch")
k3.metric("Peak attention region", cam_result.peak_region, border=True, height="stretch")
k4.metric("High-activation area", f"{cam_result.high_activation_area_pct:.1f}%", border=True, height="stretch")

# Side-by-side Original | Heatmap | Overlay
c1, c2, c3 = st.columns(3, gap="medium")
with c1:
    with st.container(border=True):
        st.markdown("**Original MRI**")
        st.image(
            cam_result.original_image,
            alt=f"Original brain MRI slice for {image_name}",
            width="stretch",
        )
with c2:
    with st.container(border=True):
        st.markdown("**Grad-CAM heatmap**")
        st.image(
            cam_result.heatmap_image,
            alt=f"Grad-CAM activation heatmap highlighting {cam_result.peak_region} region",
            width="stretch",
        )
with c3:
    with st.container(border=True):
        st.markdown("**Grad-CAM overlay**")
        st.image(
            cam_result.overlay_image,
            alt=f"Grad-CAM overlay on original MRI for {cam_result.target_label}",
            width="stretch",
        )

with st.container(border=True):
    st.subheader("Interpretation of highlighted regions", icon=":material/psychology:")
    st.markdown(cam_result.explanation_text)
    st.caption(
        "Important limitation: Grad-CAM provides coarse spatial attribution from the final convolutional "
        "feature map (e.g., 7x7 before upsampling) to support model transparency. Highlighted regions "
        "reflect features used by the neural network, not precise clinical lesion segmentation."
    )
