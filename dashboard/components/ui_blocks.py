"""Reusable UI components for the NeuroScan AI Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

from config import MEDICAL_DISCLAIMER


def render_medical_disclaimer() -> None:
    """Display the mandatory educational/research medical safety disclaimer."""
    st.warning(
        MEDICAL_DISCLAIMER,
        icon=":material/health_and_safety:",
    )


def render_missing_training_notice(section_name: str = "this view") -> None:
    """Inform the user clearly when training or evaluation outputs are not yet present."""
    st.info(
        f"Real model artifacts required for **{section_name}** were not found. "
        "NeuroScan AI never displays simulated or hardcoded results.\n\n"
        "Run the pipeline in PowerShell from the project root:\n"
        "```powershell\n"
        "python training/inspect_dataset.py\n"
        "python training/train.py\n"
        "python training/evaluate.py\n"
        "```",
        icon=":material/info:",
    )


def render_sidebar_status(state: dict) -> None:
    """Render concise platform readiness indicators in the navigation sidebar."""
    with st.sidebar:
        st.markdown("**System readiness**")
        if state["dataset_report"] is not None:
            total = state["dataset_report"].get("total_valid_images", 0)
            st.badge(f"Dataset: {total:,} scans", icon=":material/check_circle:", color="green")
        else:
            st.badge("Dataset: Not inspected", icon=":material/pending:", color="orange")

        if state["checkpoint_exists"]:
            st.badge("Model: Checkpoint ready", icon=":material/check_circle:", color="green")
        else:
            st.badge("Model: Untrained", icon=":material/pending:", color="orange")

        if state["eval_metrics"] is not None:
            acc = state["eval_metrics"]["overall_metrics"]["accuracy"] * 100.0
            st.badge(f"Test acc: {acc:.2f}%", icon=":material/verified:", color="blue")
        else:
            st.badge("Evaluation: Pending", icon=":material/pending:", color="orange")

        st.caption("CPU-only PyTorch runtime | Educational research prototype")
