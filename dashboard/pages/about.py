"""Page 6 — About NeuroScan AI, Technical Architecture, Limitations & Disclaimer."""

from __future__ import annotations

import streamlit as st

from config import DEFAULT_TRAINING_CONFIG
from dashboard.components.ui_blocks import render_medical_disclaimer

st.caption("Educational research architecture, hardware optimization, limitations, and clinical safety notice.")

render_medical_disclaimer()

col1, col2 = st.columns(2, gap="medium")

with col1:
    with st.container(border=True, height="stretch"):
        st.subheader("Project objectives", icon=":material/biotech:")
        st.markdown(
            "- **Medical Image Classification:** Classify 2D Brain MRI slices across Glioma, Meningioma, Pituitary, and No Tumor.\n"
            "- **Transfer Learning:** Fine-tune pretrained ImageNet MobileNetV3-Small on CPU-only hardware.\n"
            "- **Explainable AI:** Provide transparent Grad-CAM spatial attribution maps from the final convolutional layer.\n"
            "- **Leakage-Safe Evaluation:** Isolate a duplicate-aware held-out test split and report clinical-relevant metrics (sensitivity, specificity, macro F1, false negatives).\n"
            "- **Interactive Visualization:** Deliver an accessible, responsive Streamlit dashboard."
        )

with col2:
    with st.container(border=True, height="stretch"):
        st.subheader("Technologies used", icon=":material/memory:")
        st.markdown(
            "- **Deep Learning:** PyTorch & Torchvision (CPU-only execution)\n"
            "- **Explainability:** Custom PyTorch forward/backward hook Grad-CAM\n"
            "- **Data & Metrics:** NumPy, Pandas, Pillow, Scikit-Learn\n"
            "- **Visualization:** Plotly (interactive dashboard) & Matplotlib (static report figures)\n"
            "- **Web Interface:** Streamlit 1.68 multipage navigation\n"
            "- **Quality Assurance:** Pytest automated unit & integration suite"
        )

with st.container(border=True):
    st.subheader("Model & CPU hardware optimization", icon=":material/speed:")
    st.markdown(
        f"- **Preferred Backbone:** `{DEFAULT_TRAINING_CONFIG.architecture}` (lightweight inverted-residual CNN with Squeeze-and-Excitation blocks, ~2.5M parameters).\n"
        f"- **Input Resolution:** `{DEFAULT_TRAINING_CONFIG.image_size}x{DEFAULT_TRAINING_CONFIG.image_size}` RGB with ImageNet normalization.\n"
        f"- **8 GB RAM & Windows Compatibility:** Lazy disk-backed PyTorch `Dataset` (never loads dataset into RAM), `batch_size={DEFAULT_TRAINING_CONFIG.batch_size}`, `num_workers={DEFAULT_TRAINING_CONFIG.num_workers}`, `pin_memory=False`, and `gc.collect()` between epochs.\n"
        "- **Training Stability:** Two-stage transfer learning (head warmup + full fine-tuning), balanced inverse-frequency CrossEntropyLoss, AdamW optimizer, ReduceLROnPlateau scheduler, early stopping, and full checkpoint resumption (`last_checkpoint.pt` & `best_model.pt`)."
    )

lim1, lim2 = st.columns(2, gap="medium")
with lim1:
    with st.container(border=True, height="stretch"):
        st.subheader("Dataset limitations", icon=":material/warning:")
        st.markdown(
            "- **No Verified Patient IDs:** Public Kaggle MRI compilations lack verified patient identifiers across every slice; perceptual-hash grouping mitigates exact/near-duplicate leakage, but visually distinct slices from the same patient could still appear across splits.\n"
            "- **Multi-Source Heterogeneity:** Images combine Figshare, SARTAJ, and Br35H cohorts with varying scanner protocols, orientations, and contrast levels.\n"
            "- **2D Slice Scope:** Models inspect single 2D slices rather than full 3D DICOM MRI volumes (T1, T1c, T2, FLAIR)."
        )

with lim2:
    with st.container(border=True, height="stretch"):
        st.subheader("Project & clinical limitations", icon=":material/shield:")
        st.markdown(
            "- **Educational Prototype Only:** Not FDA/CE cleared and not prospectively validated in a hospital workflow.\n"
            "- **Coarse Attribution:** Grad-CAM highlights low-resolution convolutional feature activation (e.g., 7x7 upsampled) and is not a pixel-accurate tumor segmentation mask.\n"
            "- **Distribution Shift Sensitivity:** Performance on external clinical scans with unseen artifacts, post-surgical changes, or other tumor subtypes is unverified.\n"
            "- **Accuracy != Clinical Reliability:** High benchmark accuracy on curated public slices does not imply safe autonomous clinical triage."
        )
