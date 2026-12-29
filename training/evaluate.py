"""Independent test-set evaluation script for NeuroScan AI.

Run:
    python training/evaluate.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from config import (
    BEST_MODEL_PATH,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    CONFUSION_MATRIX_CSV,
    CONFUSION_MATRIX_PNG,
    DEFAULT_TRAINING_CONFIG,
    EVALUATION_METRICS_JSON,
    NUM_CLASSES,
    PER_CLASS_METRICS_CSV,
    PER_CLASS_METRICS_PNG,
    ROC_CURVES_PNG,
    ROC_DATA_JSON,
    SPLITS_CSV_PATH,
)
from models.architecture import build_model, get_architecture_summary
from training.dataset import BrainMRIDataset
from training.transforms import get_eval_transforms
from utils.logging_config import get_logger
from utils.metrics import compute_classification_metrics
from utils.reproducibility import get_cpu_device
from utils.visualization import (
    save_confusion_matrix_plot,
    save_per_class_metrics_plot,
    save_roc_curves_plot,
)

logger = get_logger("evaluate")


def _predict_probs_tta(model, images):
    probs = torch.softmax(model(images), dim=1)
    probs_flipped = torch.softmax(model(torch.flip(images, dims=[3])), dim=1)
    return (probs + probs_flipped) / 2.0


def evaluate_model(
    checkpoint_path: Path = BEST_MODEL_PATH,
    splits_csv: Path = SPLITS_CSV_PATH,
    batch_size: int = DEFAULT_TRAINING_CONFIG.batch_size,
    tta: bool = False,
) -> dict:
    """Evaluate a trained checkpoint on the strictly held-out test split."""
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint_path}. "
            "Run 'python training/train.py' first."
        )

    device = get_cpu_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    architecture = ckpt.get("architecture", DEFAULT_TRAINING_CONFIG.architecture)
    image_size = int(ckpt.get("image_size", DEFAULT_TRAINING_CONFIG.image_size))
    dropout = float(ckpt.get("dropout", DEFAULT_TRAINING_CONFIG.dropout))
    class_names = list(ckpt.get("class_names", CLASS_NAMES))

    model = build_model(
        architecture=architecture,
        num_classes=len(class_names),
        pretrained=False,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_ds = BrainMRIDataset(
        splits_csv=splits_csv,
        split="test",
        transform=get_eval_transforms(image_size=image_size),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=DEFAULT_TRAINING_CONFIG.num_workers,
        pin_memory=False,
    )

    y_true: List[int] = []
    y_pred: List[int] = []
    prob_batches: List[np.ndarray] = []

    start_time = time.perf_counter()
    with torch.inference_mode():
        for images, targets in tqdm(test_loader, desc="Evaluating [Test]", leave=False):
            images = images.to(device)
            if tta:
                probs = _predict_probs_tta(model, images).cpu().numpy()
            else:
                logits = model(images)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            prob_batches.append(probs)
            y_pred.extend(preds.tolist())
            y_true.extend(targets.numpy().tolist())

    eval_seconds = round(time.perf_counter() - start_time, 3)
    y_prob = np.vstack(prob_batches)

    summary, per_class_rows, cm, roc_data = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=class_names,
        display_names=CLASS_DISPLAY_NAMES,
    )

    arch_summary = get_architecture_summary(model, architecture)
    display_labels = [CLASS_DISPLAY_NAMES.get(c, c) for c in class_names]

    full_report = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(ckpt.get("epoch", 0)),
        "image_size": image_size,
        "evaluation_seconds": eval_seconds,
        "avg_inference_ms_per_image": round((eval_seconds * 1000.0) / max(1, len(y_true)), 2),
        "model_summary": arch_summary,
        "overall_metrics": summary,
        "per_class_metrics": per_class_rows,
        "confusion_matrix": {
            "labels": display_labels,
            "matrix": cm.tolist(),
        },
    }

    if tta:
        output_json = EVALUATION_METRICS_JSON.parent / "evaluation_metrics_tta.json"
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)
    else:
        output_json = EVALUATION_METRICS_JSON
        # Save JSON and CSV outputs
        EVALUATION_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(EVALUATION_METRICS_JSON, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)

        pd.DataFrame(per_class_rows).to_csv(PER_CLASS_METRICS_CSV, index=False)
        cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)
        cm_df.to_csv(CONFUSION_MATRIX_CSV)

        with open(ROC_DATA_JSON, "w", encoding="utf-8") as f:
            json.dump(roc_data, f, indent=2)

        # Save static high-resolution charts
        save_confusion_matrix_plot(cm, display_labels, CONFUSION_MATRIX_PNG)
        save_roc_curves_plot(roc_data, ROC_CURVES_PNG)
        save_per_class_metrics_plot(per_class_rows, PER_CLASS_METRICS_PNG)

    logger.info(
        "Evaluation complete | Accuracy=%.2f%% | Macro F1=%.4f | Weighted F1=%.4f | Saved to %s",
        summary["accuracy"] * 100.0,
        summary["macro_f1"],
        summary["weighted_f1"],
        output_json,
    )
    return full_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NeuroScan AI model on independent test split.")
    parser.add_argument("--checkpoint", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--splits-csv", type=Path, default=SPLITS_CSV_PATH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAINING_CONFIG.batch_size)
    parser.add_argument("--tta", action="store_true", help="Enable horizontal-flip test-time augmentation.")
    args = parser.parse_args()

    try:
        report = evaluate_model(
            checkpoint_path=args.checkpoint,
            splits_csv=args.splits_csv,
            batch_size=args.batch_size,
            tta=args.tta,
        )
        if args.tta:
            metrics = report["overall_metrics"]
            roc_auc = metrics.get("macro_roc_auc")
            roc_str = f"{roc_auc:.4f}" if roc_auc is not None else "N/A"
            print("\nTest Set Evaluation Summary (TTA):")
            print(f"Accuracy:      {metrics['accuracy'] * 100.0:.2f}% ({metrics['accuracy']:.6f})")
            print(f"Macro F1:      {metrics['macro_f1']:.4f}")
            print(f"Macro ROC-AUC: {roc_str}")
        else:
            print("\nTest Set Evaluation Summary:")
            print(json.dumps(report["overall_metrics"], indent=2))
        return 0
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        print(f"\n[ERROR] {exc}")
        return 1
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
