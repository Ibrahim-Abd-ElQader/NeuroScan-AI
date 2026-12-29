"""Page 2 — Live MRI Upload, Validation, and Deep Learning Prediction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import CLASS_DISPLAY_NAMES, CLASS_NAMES, PROJECT_ROOT
from dashboard.components.data_loader import get_predictor, load_dashboard_state
from dashboard.components.ui_blocks import (
    render_medical_disclaimer,
    render_missing_training_notice,
)
from training.transforms import InvalidImageError, load_rgb_image
from utils.visualization import plotly_probability_chart

st.caption("Upload a Brain MRI slice (JPG, JPEG, or PNG) to run real-time CPU classification.")
render_medical_disclaimer()

predictor = get_predictor()
if predictor is None:
    render_missing_training_notice("MRI analysis and prediction")
    st.stop()

state = load_dashboard_state()
splits_df = state["splits_df"]

col_upload, col_sample = st.columns([2, 1], vertical_alignment="top")

with col_upload:
    uploaded_file = st.file_uploader(
        "Upload Brain MRI image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        key="mri_file_uploader",
        help="Supported formats: JPG, JPEG, PNG.",
    )

with col_sample:
    st.markdown("**Or load a held-out test MRI**")
    if splits_df is not None:
        test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
        if not test_df.empty:
            selected_cls = st.selectbox(
                "Sample true class",
                options=list(CLASS_NAMES),
                format_func=lambda c: CLASS_DISPLAY_NAMES[c],
                key="sample_test_class",
            )
            cls_rows = test_df[test_df["class_name"] == selected_cls].head(20).reset_index(drop=True)
            if cls_rows.empty:
                st.caption("No test samples for this class in the current split.")
            else:
                idx_key = f"sample_test_idx_{selected_cls}"
                if idx_key in st.session_state and st.session_state[idx_key] >= len(cls_rows):
                    st.session_state[idx_key] = 0
                sample_idx = st.number_input(
                    "Sample index",
                    min_value=0,
                    max_value=len(cls_rows) - 1,
                    value=0,
                    step=1,
                    key=idx_key,
                )
                if st.button("Load test sample", icon=":material/upload_file:", width="stretch"):
                    row = cls_rows.iloc[int(sample_idx)]
                    sample_path = PROJECT_ROOT / str(row["relative_path"])
                    if sample_path.exists():
                        st.session_state.mri_image_bytes = sample_path.read_bytes()
                        st.session_state.mri_image_name = (
                            f"{sample_path.name} (true: {CLASS_DISPLAY_NAMES[selected_cls]})"
                        )
                        st.session_state.last_prediction = None
                        st.rerun()
        else:
            st.caption("No test split samples available.")
    else:
        st.caption("Run dataset inspection to browse test samples.")

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    if raw_bytes != st.session_state.mri_image_bytes:
        st.session_state.mri_image_bytes = raw_bytes
        st.session_state.mri_image_name = uploaded_file.name
        st.session_state.last_prediction = None

image_bytes = st.session_state.mri_image_bytes
image_name = st.session_state.mri_image_name

if image_bytes is None:
    st.info("Upload an MRI image above or load a held-out test sample to begin analysis.", icon=":material/info:")
    st.stop()

# Validate image before prediction
clean_filename = image_name.split(" (true:")[0] if image_name else "upload.png"
try:
    validated_img = load_rgb_image(image_bytes, filename=clean_filename)
except InvalidImageError as exc:
    st.error(f"Invalid MRI image: {exc}", icon=":material/error:")
    st.stop()

preview_col, result_col = st.columns([1, 1.35], gap="large")

with preview_col:
    with st.container(border=True):
        st.subheader("Input MRI preview", icon=":material/visibility:")
        st.image(
            validated_img,
            caption=f"File: {image_name}",
            alt=f"Uploaded brain MRI preview for {image_name}",
            width="stretch",
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Width", f"{validated_img.width} px")
        m2.metric("Height", f"{validated_img.height} px")
        m3.metric("Model input", f"{predictor.image_size}x{predictor.image_size}")

        run_clicked = st.button(
            "Run MRI classification",
            type="primary",
            icon=":material/biotech:",
            width="stretch",
            key="run_prediction_btn",
        )

if run_clicked:
    try:
        prediction = predictor.predict(image_bytes, filename=clean_filename)
        st.session_state.last_prediction = prediction
    except InvalidImageError as exc:
        st.error(f"Image validation failed during inference: {exc}", icon=":material/error:")
        st.stop()
    except Exception as exc:
        st.error(f"Unexpected inference error: {exc}", icon=":material/error:")
        st.stop()

with result_col:
    with st.container(border=True):
        st.subheader("Prediction results", icon=":material/analytics:")
        pred = st.session_state.last_prediction
        if pred is None:
            st.info(
                "Click **Run MRI classification** to compute 4-class probabilities using the trained model.",
                icon=":material/info:",
            )
        else:
            kpi1, kpi2, kpi3 = st.columns(3)
            kpi1.metric("Predicted class", pred.predicted_label, border=True, height="stretch")
            kpi2.metric("Confidence", f"{pred.confidence * 100:.2f}%", border=True, height="stretch")
            kpi3.metric("Inference time", f"{pred.inference_time_ms:.2f} ms", border=True, height="stretch")

            fig = plotly_probability_chart(pred.probabilities)
            fig.update_layout(
                plot_bgcolor="rgba(12,24,38,0)",
                paper_bgcolor="rgba(12,24,38,0)",
                font=dict(color="#E8F2FF"),
                xaxis=dict(gridcolor="rgba(34,211,238,0.12)"),
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt=(
                    f"Probability distribution across all four brain MRI classes, "
                    f"highest for {pred.predicted_label} at {pred.confidence * 100:.1f}%"
                ),
            )

            prob_rows = [
                {
                    "Class": CLASS_DISPLAY_NAMES[c],
                    "Probability (%)": round(pred.probabilities[c] * 100.0, 2),
                }
                for c in sorted(CLASS_NAMES, key=lambda k: pred.probabilities[k], reverse=True)
            ]
            st.dataframe(
                pd.DataFrame(prob_rows),
                hide_index=True,
                width="stretch",
                alt="Sorted class probability table for the uploaded MRI image",
            )
            st.caption(
                f"Architecture: `{pred.architecture}` (checkpoint epoch {pred.checkpoint_epoch}). "
                "Open **Explainable AI** in the sidebar to inspect Grad-CAM heatmaps for this scan."
            )
