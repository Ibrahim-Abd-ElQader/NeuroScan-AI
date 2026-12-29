"""Evaluation metric computation for multiclass Brain MRI classification."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def compute_specificity_per_class(cm: np.ndarray) -> np.ndarray:
    """Compute per-class specificity = TN / (TN + FP) from a confusion matrix."""
    total = cm.sum()
    specificities = np.zeros(cm.shape[0], dtype=np.float64)
    for idx in range(cm.shape[0]):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = total - (tp + fp + fn)
        denom = tn + fp
        specificities[idx] = float(tn / denom) if denom > 0 else 0.0
    return specificities


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: np.ndarray,
    class_names: Sequence[str],
    display_names: Dict[str, str],
) -> Tuple[dict, list[dict], np.ndarray, dict]:
    """Compute comprehensive overall, per-class, confusion matrix, and ROC metrics."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    specificity = compute_specificity_per_class(cm)

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_specificity = float(np.mean(specificity))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    weighted_precision = float(
        precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
        )[0]
    )
    weighted_recall = float(
        precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
        )[1]
    )

    # One-vs-Rest ROC curves and ROC-AUC
    y_true_bin = label_binarize(y_true_arr, classes=labels)
    roc_data: dict[str, object] = {"per_class": {}, "macro_roc_auc": None, "weighted_roc_auc": None}

    per_class_auc: List[float | None] = []
    for idx, cls_name in enumerate(class_names):
        cls_true = y_true_bin[:, idx]
        if len(np.unique(cls_true)) < 2:
            per_class_auc.append(None)
            roc_data["per_class"][cls_name] = {
                "display_name": display_names.get(cls_name, cls_name),
                "fpr": [0.0, 1.0],
                "tpr": [0.0, 1.0],
                "auc": None,
            }
        else:
            fpr, tpr, _ = roc_curve(cls_true, y_prob_arr[:, idx])
            cls_auc = float(auc(fpr, tpr))
            per_class_auc.append(cls_auc)
            roc_data["per_class"][cls_name] = {
                "display_name": display_names.get(cls_name, cls_name),
                "fpr": [float(v) for v in fpr],
                "tpr": [float(v) for v in tpr],
                "auc": cls_auc,
            }

    try:
        if len(np.unique(y_true_arr)) == num_classes:
            roc_data["macro_roc_auc"] = float(
                roc_auc_score(y_true_arr, y_prob_arr, multi_class="ovr", average="macro")
            )
            roc_data["weighted_roc_auc"] = float(
                roc_auc_score(y_true_arr, y_prob_arr, multi_class="ovr", average="weighted")
            )
    except ValueError:
        pass

    per_class_rows: list[dict] = []
    for idx, cls_name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        per_class_rows.append(
            {
                "class_name": cls_name,
                "display_name": display_names.get(cls_name, cls_name),
                "support": int(support[idx]),
                "precision": float(precision[idx]),
                "recall_sensitivity": float(recall[idx]),
                "specificity": float(specificity[idx]),
                "f1_score": float(f1[idx]),
                "roc_auc": per_class_auc[idx],
                "false_negatives": fn,
                "false_positives": fp,
            }
        )

    summary = {
        "num_samples": int(len(y_true_arr)),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall_sensitivity": macro_recall,
        "macro_specificity": macro_specificity,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "macro_roc_auc": roc_data["macro_roc_auc"],
        "weighted_roc_auc": roc_data["weighted_roc_auc"],
        "total_false_negatives_tumor_classes": int(
            sum(
                row["false_negatives"]
                for row in per_class_rows
                if row["class_name"] != "notumor"
            )
        ),
    }

    return summary, per_class_rows, cm, roc_data
