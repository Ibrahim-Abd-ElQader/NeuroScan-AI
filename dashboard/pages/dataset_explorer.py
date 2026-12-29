"""Page 5 — Dataset Explorer, Integrity Report, and Preprocessing Summary."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps

from config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    DEFAULT_TRAINING_CONFIG,
    PROJECT_ROOT,
)
from dashboard.components.data_loader import load_dashboard_state
from dashboard.components.ui_blocks import render_missing_training_notice
from training.transforms import get_preprocessing_summary
from utils.visualization import CLASS_COLORS

st.caption("Explore validated Brain MRI class counts, split integrity, image properties, and sample scans.")

state = load_dashboard_state()
report = state["dataset_report"]
splits_df = state["splits_df"]

if report is None:
    render_missing_training_notice("dataset exploration")
    st.stop()

# Integrity & Split Summary KPIs
with st.grid(4, gap="medium"):
    st.metric(
        "Validated images",
        f"{report['total_valid_images']:,}",
        delta=f"Discovered: {report['total_discovered_files']:,}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Corrupted skipped",
        f"{report['corrupted_images_count']}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Exact duplicates removed",
        f"{report['exact_duplicates_removed']}",
        delta=f"Near-dup extras: {report['near_duplicate_images_extra']}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Leaked groups across splits",
        f"{report['leaked_groups_across_splits']}",
        delta="Zero leakage verified" if report["leaked_groups_across_splits"] == 0 else "Warning",
        border=True,
        height="stretch",
    )

# Interactive Class Distribution & Split Breakdown
col_chart, col_split = st.columns([1.2, 1], gap="medium")
counts = report["images_per_class"]
pcts = report["class_distribution_percent"]

with col_chart:
    with st.container(border=True):
        chart_df = pd.DataFrame(
            [
                {
                    "Class": CLASS_DISPLAY_NAMES[c],
                    "Key": c,
                    "Count": counts[c],
                    "Share (%)": pcts[c],
                }
                for c in CLASS_NAMES
            ]
        )
        fig = px.bar(
            chart_df,
            x="Class",
            y="Count",
            color="Key",
            color_discrete_map=CLASS_COLORS,
            text="Count",
            title="Validated Image Count per Class",
        )
        fig.update_layout(
            showlegend=False,
            height=360,
            plot_bgcolor="rgba(12,24,38,0)",
            paper_bgcolor="rgba(12,24,38,0)",
            font=dict(color="#E8F2FF"),
            xaxis=dict(gridcolor="rgba(34,211,238,0.12)"),
            yaxis=dict(gridcolor="rgba(34,211,238,0.12)"),
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Bar chart of validated Brain MRI image counts across the four classes",
        )

with col_split:
    with st.container(border=True):
        st.subheader("Train / Val / Test split counts", icon=":material/dataset:")
        st.caption(f"Strategy: {report['split_strategy']}")
        split_rows = []
        for sp_key, sp_label in (("train", "Train"), ("val", "Validation"), ("test", "Test (isolated)")):
            sp_info = report["split_counts"][sp_key]
            row = {"Split": sp_label, "Total": sp_info["total"]}
            for c in CLASS_NAMES:
                row[CLASS_DISPLAY_NAMES[c]] = sp_info["by_class"][c]
            split_rows.append(row)
        st.dataframe(
            pd.DataFrame(split_rows),
            hide_index=True,
            width="stretch",
            alt="Image counts across train, validation, and test splits for every class",
        )

# Sample MRI Gallery
if splits_df is not None and not splits_df.empty:
    with st.container(border=True):
        st.subheader("Sample MRI images", icon=":material/visibility:")
        gallery_cls = st.segmented_control(
            "Filter sample class",
            options=list(CLASS_NAMES),
            default="glioma",
            format_func=lambda c: CLASS_DISPLAY_NAMES[c],
            key="explorer_sample_class",
        )
        if gallery_cls is None:
            gallery_cls = "glioma"

        subset = splits_df[splits_df["class_name"] == gallery_cls].head(4)
        cols = st.columns(4, gap="small")
        for col, (_, row) in zip(cols, subset.iterrows()):
            img_path = PROJECT_ROOT / str(row["relative_path"])
            if img_path.exists():
                with Image.open(img_path) as img:
                    thumb = ImageOps.fit(img.convert("RGB"), (224, 224))
                    col.image(
                        thumb,
                        caption=f"{CLASS_DISPLAY_NAMES[gallery_cls]} ({row['width']}x{row['height']}, {row['split']})",
                        alt=f"Sample {CLASS_DISPLAY_NAMES[gallery_cls]} MRI slice from {row['split']} split",
                        width="stretch",
                    )

# Dimensions, Formats, and Preprocessing Details
dim_col, prep_col = st.columns(2, gap="medium")
dims = report["dimensions_summary"]

with dim_col:
    with st.container(border=True):
        st.subheader("Image dimensions & formats", icon=":material/analytics:")
        st.markdown(
            f"- **Width range:** {dims['min_width']} – {dims['max_width']} px (mean {dims['mean_width']} px)\n"
            f"- **Height range:** {dims['min_height']} – {dims['max_height']} px (mean {dims['mean_height']} px)\n"
            f"- **File formats:** {report['image_formats']}\n"
            f"- **Color modes:** {report['image_color_modes']}"
        )
        top_res = pd.DataFrame(
            [{"Resolution": k, "Images": v} for k, v in dims.get("top_resolutions", {}).items()]
        )
        if not top_res.empty:
            st.dataframe(
                top_res,
                hide_index=True,
                width="stretch",
                alt="Most frequent raw MRI image resolutions in the dataset",
            )

with prep_col:
    with st.container(border=True):
        st.subheader("Preprocessing & augmentation", icon=":material/tune:")
        prep = get_preprocessing_summary(DEFAULT_TRAINING_CONFIG.image_size)
        st.markdown(f"**Target input:** `{prep['image_size'][0]}x{prep['image_size'][1]}` {prep['color_mode']}")
        st.markdown("**Training-only augmentations:**")
        for item in prep["train_augmentations"]:
            st.markdown(f"- {item}")
        st.markdown("**Validation / Inference pipeline:**")
        for item in prep["eval_inference_pipeline"]:
            st.markdown(f"- {item}")

# Source, License, and Documented Limitations
with st.container(border=True):
    st.subheader("Dataset source, license & limitations", icon=":material/info:")
    info = report["dataset_info"]
    st.markdown(
        f"- **Dataset:** {info['name']}\n"
        f"- **Author:** {info['author']}\n"
        f"- **Source URL:** {info['url']}\n"
        f"- **License:** {info['license']}\n"
        f"- **Description:** {info['description']}"
    )
    st.markdown("**Documented dataset limitations:**")
    for lim in report.get("limitations", []):
        st.markdown(f"- {lim}")
