"""Page 4 — Independent Test-Set Model Performance and Training Curves."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.data_loader import load_dashboard_state
from dashboard.components.ui_blocks import (
    render_medical_disclaimer,
    render_missing_training_notice,
)
from utils.visualization import (
    plotly_confusion_matrix,
    plotly_per_class_bar,
    plotly_roc_curves,
    plotly_training_curves,
)

def _style_dark_fig(fig):
    fig.update_layout(
        plot_bgcolor="rgba(12,24,38,0)",
        paper_bgcolor="rgba(12,24,38,0)",
        font=dict(color="#E8F2FF"),
    )
    fig.update_xaxes(gridcolor="rgba(34,211,238,0.12)")
    fig.update_yaxes(gridcolor="rgba(34,211,238,0.12)")
    return fig


st.caption("Genuine evaluation metrics computed strictly on the isolated test partition.")
render_medical_disclaimer()

state = load_dashboard_state()
eval_metrics = state["eval_metrics"]
history = state["training_history"]
roc_data = state["roc_data"]
per_class_df = state["per_class_df"]

if eval_metrics is None:
    render_missing_training_notice("model performance analytics")
    if history:
        st.subheader("Training history (evaluation pending)", icon=":material/show_chart:")
        st.plotly_chart(
            _style_dark_fig(plotly_training_curves(history)),
            width="stretch",
            alt="Training and validation accuracy and loss curves across epochs",
        )
    st.stop()

overall = eval_metrics["overall_metrics"]
model_summary = eval_metrics["model_summary"]

# Top KPI wall
with st.grid(4, gap="medium"):
    st.metric(
        "Test accuracy",
        f"{overall['accuracy'] * 100:.2f}%",
        delta=f"{overall['num_samples']} test scans",
        border=True,
        height="stretch",
    )
    st.metric(
        "Macro F1-score",
        f"{overall['macro_f1']:.4f}",
        delta=f"Weighted F1: {overall['weighted_f1']:.4f}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Macro sensitivity (recall)",
        f"{overall['macro_recall_sensitivity'] * 100:.2f}%",
        delta=f"Specificity: {overall['macro_specificity'] * 100:.2f}%",
        border=True,
        height="stretch",
    )
    roc_auc_str = (
        f"{overall['macro_roc_auc']:.4f}"
        if overall.get("macro_roc_auc") is not None
        else "N/A"
    )
    st.metric(
        "Macro ROC-AUC",
        roc_auc_str,
        delta=f"Tumor FN: {overall['total_false_negatives_tumor_classes']}",
        border=True,
        height="stretch",
        help="Total false negatives across Glioma, Meningioma, and Pituitary classes.",
    )

st.caption(
    f"Model: `{model_summary['architecture']}` | Checkpoint epoch: {eval_metrics['checkpoint_epoch']} | "
    f"Input size: {eval_metrics['image_size']}x{eval_metrics['image_size']} | "
    f"Avg CPU inference: {eval_metrics['avg_inference_ms_per_image']:.2f} ms/image | "
    f"Total params: {model_summary['total_parameters']:,}"
)

# Confusion matrix + ROC curves
col_cm, col_roc = st.columns(2, gap="medium")
with col_cm:
    with st.container(border=True):
        cm_info = eval_metrics["confusion_matrix"]
        st.plotly_chart(
            _style_dark_fig(plotly_confusion_matrix(cm_info["matrix"], cm_info["labels"])),
            width="stretch",
            alt="Confusion matrix comparing true and predicted brain MRI classes on test set",
        )

with col_roc:
    with st.container(border=True):
        if roc_data is not None:
            st.plotly_chart(
                _style_dark_fig(plotly_roc_curves(roc_data)),
                width="stretch",
                alt="One-vs-Rest ROC curves and AUC scores for all four MRI classes",
            )
        else:
            st.info("ROC curve data not found.", icon=":material/info:")

# Per-class bar chart & table
per_class_rows = eval_metrics.get("per_class_metrics", [])
if per_class_rows:
    with st.container(border=True):
        st.plotly_chart(
            _style_dark_fig(plotly_per_class_bar(per_class_rows)),
            width="stretch",
            alt="Grouped bar chart of per-class precision, recall, specificity, and F1-score",
        )

    st.subheader("Per-class evaluation table", icon=":material/table_chart:")
    display_df = per_class_df.copy() if per_class_df is not None else pd.DataFrame(per_class_rows)
    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch",
        alt="Detailed per-class metrics including precision, recall, specificity, F1, and false negatives",
    )

# Training vs Validation curves
if history:
    with st.container(border=True):
        st.subheader("Training vs validation learning curves", icon=":material/monitoring:")
        st.plotly_chart(
            _style_dark_fig(plotly_training_curves(history)),
            width="stretch",
            alt="Epoch-by-epoch training and validation accuracy and cross-entropy loss curves",
        )
        hist_df = pd.DataFrame(history)
        st.caption(
            f"Completed {len(hist_df)} epochs | Peak process RSS: "
            f"{hist_df['process_rss_mb'].max():.1f} MB | "
            f"Total recorded training time: {hist_df['epoch_seconds'].sum():.1f} s"
        )
