"""Visualization utilities for static report charts and interactive Plotly plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")  # Headless-safe backend on Windows
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

from config import CLASS_DISPLAY_NAMES, CLASS_NAMES

# Consistent medical AI color palette (deep navy, clinical cyan, slate, alert tones)
NAVY = "#0F172A"
NAVY_LIGHT = "#1E293B"
CYAN = "#06B6D4"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"

CLASS_COLORS: Dict[str, str] = {
    "glioma": "#2563EB",
    "meningioma": "#06B6D4",
    "pituitary": "#0D9488",
    "notumor": "#475569",
}


def save_class_distribution_chart(class_counts: Dict[str, int], output_path: Path) -> None:
    """Save a clean horizontal/vertical bar chart of dataset class counts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [CLASS_DISPLAY_NAMES.get(c, c) for c in CLASS_NAMES]
    counts = [int(class_counts.get(c, 0)) for c in CLASS_NAMES]
    colors = [CLASS_COLORS.get(c, BLUE) for c in CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="none")
    ax.set_title("Brain MRI Dataset — Class Distribution", fontsize=13, fontweight="bold", color=NAVY, pad=12)
    ax.set_ylabel("Number of Images", fontsize=10, color=NAVY)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_count = max(counts) if counts else 1
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_count * 0.02,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_ylim(0, max_count * 1.16 if max_count > 0 else 10)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_sample_images_grid(
    samples_by_class: Dict[str, List[Path]],
    output_path: Path,
    samples_per_class: int = 3,
) -> None:
    """Save a grid visualizing representative sample MRIs from each class."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = len(CLASS_NAMES)
    cols = samples_per_class
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 2.8), dpi=140)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, cls_name in enumerate(CLASS_NAMES):
        paths = samples_by_class.get(cls_name, [])
        display = CLASS_DISPLAY_NAMES.get(cls_name, cls_name)
        for c_idx in range(cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx < len(paths) and paths[c_idx].exists():
                try:
                    with Image.open(paths[c_idx]) as img:
                        rgb = img.convert("RGB")
                        ax.imshow(rgb)
                        ax.set_title(
                            f"{display} ({img.width}x{img.height})",
                            fontsize=9,
                            color=NAVY,
                        )
                except Exception:
                    ax.text(0.5, 0.5, "Unreadable", ha="center", va="center")
            else:
                ax.text(0.5, 0.5, f"No sample\n({display})", ha="center", va="center", color=SLATE)
                ax.set_facecolor("#F1F5F9")

    fig.suptitle("NeuroScan AI — Dataset Sample MRI Slices by Class", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(history: List[dict], output_path: Path) -> None:
    """Save Training vs Validation Loss and Accuracy plots."""
    if not history:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] * 100.0 for row in history]
    val_acc = [row["val_acc"] * 100.0 for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

    ax1.plot(epochs, train_acc, marker="o", color=BLUE, linewidth=2, label="Train Accuracy")
    ax1.plot(epochs, val_acc, marker="s", color=CYAN, linewidth=2, label="Validation Accuracy")
    ax1.set_title("Training vs Validation Accuracy", fontsize=12, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend()
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(epochs, train_loss, marker="o", color=NAVY, linewidth=2, label="Train Loss")
    ax2.plot(epochs, val_loss, marker="s", color=AMBER, linewidth=2, label="Validation Loss")
    ax2.set_title("Training vs Validation Loss", fontsize=12, fontweight="bold", color=NAVY)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(
    cm: np.ndarray,
    display_labels: Sequence[str],
    output_path: Path,
) -> None:
    """Save confusion matrix heatmap PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(display_labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(display_labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(display_labels, fontsize=9)
    ax.set_ylabel("True Class", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_title("Test Set Confusion Matrix", fontsize=12, fontweight="bold", color=NAVY, pad=10)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else NAVY,
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_roc_curves_plot(roc_data: dict, output_path: Path) -> None:
    """Save One-vs-Rest multiclass ROC curves PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=150)
    per_class = roc_data.get("per_class", {})
    for cls_name, info in per_class.items():
        auc_val = info.get("auc")
        label_auc = f"{auc_val:.3f}" if auc_val is not None else "N/A"
        ax.plot(
            info["fpr"],
            info["tpr"],
            linewidth=2,
            color=CLASS_COLORS.get(cls_name, BLUE),
            label=f"{info['display_name']} (AUC = {label_auc})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1.2, label="Random Chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax.set_title("One-vs-Rest ROC Curves (Test Set)", fontsize=12, fontweight="bold", color=NAVY)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_per_class_metrics_plot(per_class_rows: List[dict], output_path: Path) -> None:
    """Save grouped bar chart of per-class precision, recall, specificity, and F1."""
    if not per_class_rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r["display_name"] for r in per_class_rows]
    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    metrics_spec = [
        ("precision", "Precision", BLUE),
        ("recall_sensitivity", "Recall (Sensitivity)", CYAN),
        ("specificity", "Specificity", TEAL),
        ("f1_score", "F1-Score", NAVY),
    ]
    for idx, (key, title, color) in enumerate(metrics_spec):
        vals = [r[key] * 100.0 for r in per_class_rows]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=title, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title("Per-Class Test Performance Breakdown", fontsize=12, fontweight="bold", color=NAVY)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Interactive Plotly charts for the Streamlit dashboard
# ---------------------------------------------------------------------------


def plotly_probability_chart(probabilities: Dict[str, float]) -> go.Figure:
    """Create a horizontal interactive probability distribution bar chart."""
    ordered_classes = list(CLASS_NAMES)
    labels = [CLASS_DISPLAY_NAMES[c] for c in ordered_classes]
    probs_pct = [float(probabilities.get(c, 0.0)) * 100.0 for c in ordered_classes]
    colors = [CLASS_COLORS[c] for c in ordered_classes]

    fig = go.Figure(
        go.Bar(
            x=probs_pct,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{p:.2f}%" for p in probs_pct],
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Class Probability Distribution",
        xaxis=dict(title="Confidence (%)", range=[0, 105], gridcolor="#E2E8F0"),
        yaxis=dict(title="", autorange="reversed"),
        height=300,
        margin=dict(l=20, r=20, t=45, b=30),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=NAVY),
    )
    return fig


def plotly_confusion_matrix(cm: List[List[int]], labels: List[str]) -> go.Figure:
    """Create an interactive Plotly heatmap for the confusion matrix."""
    cm_arr = np.asarray(cm, dtype=int)
    fig = px.imshow(
        cm_arr,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Class", y="True Class", color="Count"),
        title="Test Set Confusion Matrix",
    )
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="white",
        font=dict(color=NAVY),
    )
    return fig


def plotly_roc_curves(roc_data: dict) -> go.Figure:
    """Create interactive One-vs-Rest ROC curves using Plotly."""
    fig = go.Figure()
    per_class = roc_data.get("per_class", {})
    for cls_name, info in per_class.items():
        auc_val = info.get("auc")
        auc_str = f"{auc_val:.3f}" if auc_val is not None else "N/A"
        fig.add_trace(
            go.Scatter(
                x=info["fpr"],
                y=info["tpr"],
                mode="lines",
                name=f"{info['display_name']} (AUC={auc_str})",
                line=dict(color=CLASS_COLORS.get(cls_name, BLUE), width=2.5),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=SLATE, width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        title="One-vs-Rest ROC Curves (Test Set)",
        xaxis=dict(title="False Positive Rate", range=[0, 1], gridcolor="#E2E8F0"),
        yaxis=dict(title="True Positive Rate", range=[0, 1.03], gridcolor="#E2E8F0"),
        height=420,
        margin=dict(l=20, r=20, t=50, b=30),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=NAVY),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


def plotly_training_curves(history: List[dict]) -> go.Figure:
    """Create interactive dual-subplot Training vs Validation accuracy & loss chart."""
    from plotly.subplots import make_subplots

    epochs = [h["epoch"] for h in history]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Training vs Validation Accuracy (%)", "Training vs Validation Loss"),
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["train_acc"] * 100 for h in history],
            mode="lines+markers",
            name="Train Acc",
            line=dict(color=BLUE, width=2.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["val_acc"] * 100 for h in history],
            mode="lines+markers",
            name="Val Acc",
            line=dict(color=CYAN, width=2.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["train_loss"] for h in history],
            mode="lines+markers",
            name="Train Loss",
            line=dict(color=NAVY, width=2.5),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["val_loss"] for h in history],
            mode="lines+markers",
            name="Val Loss",
            line=dict(color=AMBER, width=2.5),
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        height=390,
        margin=dict(l=20, r=20, t=55, b=30),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=NAVY),
    )
    fig.update_xaxes(title_text="Epoch", gridcolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#E2E8F0")
    return fig


def plotly_per_class_bar(per_class_rows: List[dict]) -> go.Figure:
    """Create an interactive grouped bar chart of per-class performance metrics."""
    labels = [r["display_name"] for r in per_class_rows]
    fig = go.Figure()
    for key, name, color in (
        ("precision", "Precision", BLUE),
        ("recall_sensitivity", "Recall (Sensitivity)", CYAN),
        ("specificity", "Specificity", TEAL),
        ("f1_score", "F1-Score", NAVY),
    ):
        fig.add_trace(
            go.Bar(
                name=name,
                x=labels,
                y=[r[key] * 100 for r in per_class_rows],
                marker_color=color,
                text=[f"{r[key] * 100:.1f}%" for r in per_class_rows],
                textposition="outside",
            )
        )
    fig.update_layout(
        title="Per-Class Performance Metrics (%)",
        barmode="group",
        yaxis=dict(title="Score (%)", range=[0, 112], gridcolor="#E2E8F0"),
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=NAVY),
    )
    return fig
