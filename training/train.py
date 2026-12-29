"""CPU-optimized training script for NeuroScan AI with checkpointing and early stopping.

Run:
    python training/train.py
    python training/train.py --epochs 15 --batch-size 8 --img-size 224
    python training/train.py --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from config import (
    BEST_MODEL_PATH,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_TRAINING_CONFIG,
    LAST_CHECKPOINT_PATH,
    NUM_CLASSES,
    SPLITS_CSV_PATH,
    TRAINING_CURVES_PNG,
    TRAINING_HISTORY_CSV,
    TRAINING_HISTORY_JSON,
)
from models.architecture import build_model, count_parameters, set_backbone_trainable
from training.dataset import create_dataloaders
from utils.logging_config import get_logger
from utils.reproducibility import get_cpu_device, set_seed
from utils.visualization import save_training_curves

logger = get_logger("train")


def _get_memory_stats_mb() -> Dict[str, float]:
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / (1024.0 ** 2)
    vm = psutil.virtual_memory()
    return {
        "process_rss_mb": round(rss_mb, 1),
        "system_ram_used_pct": round(float(vm.percent), 1),
        "system_ram_available_mb": round(vm.available / (1024.0 ** 2), 1),
    }


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    desc: str = "Train",
) -> tuple[float, float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for images, targets in tqdm(loader, desc=desc, leave=False):
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1).detach().cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.detach().cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    correct = sum(int(p == t) for p, t in zip(all_preds, all_targets))
    accuracy = correct / max(1, total_samples)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, accuracy, macro_f1


def _save_history_artifacts(history: List[dict]) -> None:
    TRAINING_HISTORY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_HISTORY_JSON, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    pd.DataFrame(history).to_csv(TRAINING_HISTORY_CSV, index=False)
    save_training_curves(history, TRAINING_CURVES_PNG)


def train_model(
    splits_csv: Path = SPLITS_CSV_PATH,
    architecture: str = DEFAULT_TRAINING_CONFIG.architecture,
    image_size: int = DEFAULT_TRAINING_CONFIG.image_size,
    batch_size: int = DEFAULT_TRAINING_CONFIG.batch_size,
    epochs: int = DEFAULT_TRAINING_CONFIG.epochs,
    learning_rate: float = DEFAULT_TRAINING_CONFIG.learning_rate,
    weight_decay: float = DEFAULT_TRAINING_CONFIG.weight_decay,
    patience: int = DEFAULT_TRAINING_CONFIG.early_stopping_patience,
    freeze_backbone_epochs: int = DEFAULT_TRAINING_CONFIG.freeze_backbone_epochs,
    pretrained: bool = DEFAULT_TRAINING_CONFIG.pretrained,
    use_class_weights: bool = True,
    resume: bool = False,
    seed: int = DEFAULT_TRAINING_CONFIG.seed,
) -> dict:
    """Train Brain MRI classifier on CPU with checkpointing, early stopping, and resume."""
    set_seed(seed)
    device = get_cpu_device()

    logger.info(
        "Starting training | arch=%s | img_size=%d | batch_size=%d | epochs=%d | device=%s",
        architecture,
        image_size,
        batch_size,
        epochs,
        device,
    )

    train_loader, val_loader, _, train_ds = create_dataloaders(
        splits_csv=splits_csv,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=DEFAULT_TRAINING_CONFIG.num_workers,
        pin_memory=DEFAULT_TRAINING_CONFIG.pin_memory,
    )

    model = build_model(
        architecture=architecture,
        num_classes=NUM_CLASSES,
        pretrained=pretrained,
        dropout=DEFAULT_TRAINING_CONFIG.dropout,
    ).to(device)

    if use_class_weights:
        class_weights = train_ds.compute_class_weights().to(device)
        logger.info("Using balanced class weights: %s", [round(float(w), 3) for w in class_weights])
    else:
        class_weights = None

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    start_epoch = 1
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_without_improvement = 0
    history: List[dict] = []

    if resume and LAST_CHECKPOINT_PATH.exists():
        logger.info("Resuming training from checkpoint: %s", LAST_CHECKPOINT_PATH)
        ckpt = torch.load(LAST_CHECKPOINT_PATH, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_val_acc = float(ckpt.get("best_val_acc", 0.0))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        history = list(ckpt.get("history", []))
        logger.info("Resumed at epoch %d (best_val_f1=%.4f)", start_epoch, best_val_f1)
    elif resume:
        logger.warning("--resume requested, but no checkpoint found at %s. Starting fresh.", LAST_CHECKPOINT_PATH)

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    training_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()

        # Optional staged transfer learning: freeze backbone for initial warmup epochs
        if freeze_backbone_epochs > 0 and epoch <= freeze_backbone_epochs:
            set_backbone_trainable(model, architecture, trainable=False)
        else:
            set_backbone_trainable(model, architecture, trainable=True)

        total_params, trainable_params = count_parameters(model)
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc, train_f1 = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            desc=f"Epoch {epoch}/{epochs} [Train]",
        )
        val_loss, val_acc, val_f1 = _run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            desc=f"Epoch {epoch}/{epochs} [Val]",
        )

        scheduler.step(val_loss)
        epoch_seconds = round(time.perf_counter() - epoch_start, 2)
        mem = _get_memory_stats_mb()

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_acc": round(val_acc, 5),
            "train_macro_f1": round(train_f1, 5),
            "val_macro_f1": round(val_f1, 5),
            "lr": float(current_lr),
            "epoch_seconds": epoch_seconds,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "process_rss_mb": mem["process_rss_mb"],
            "system_ram_used_pct": mem["system_ram_used_pct"],
        }
        history.append(epoch_record)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f val_loss=%.4f | train_acc=%.2f%% val_acc=%.2f%% | "
            "val_f1=%.4f | time=%.1fs | RSS=%.1fMB",
            epoch,
            epochs,
            train_loss,
            val_loss,
            train_acc * 100.0,
            val_acc * 100.0,
            val_f1,
            epoch_seconds,
            mem["process_rss_mb"],
        )

        improved = (val_f1 > best_val_f1 + DEFAULT_TRAINING_CONFIG.min_delta) or (
            abs(val_f1 - best_val_f1) <= DEFAULT_TRAINING_CONFIG.min_delta
            and val_loss < best_val_loss - DEFAULT_TRAINING_CONFIG.min_delta
        )

        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_without_improvement = 0
            best_payload = {
                "epoch": epoch,
                "architecture": architecture,
                "image_size": image_size,
                "num_classes": NUM_CLASSES,
                "class_names": list(CLASS_NAMES),
                "class_to_idx": dict(CLASS_TO_IDX),
                "dropout": DEFAULT_TRAINING_CONFIG.dropout,
                "best_val_f1": best_val_f1,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "model_state_dict": model.state_dict(),
                "history": history,
            }
            torch.save(best_payload, BEST_MODEL_PATH)
            logger.info("Saved new best checkpoint to %s (val_f1=%.4f)", BEST_MODEL_PATH, best_val_f1)
        else:
            epochs_without_improvement += 1

        last_payload = {
            "epoch": epoch,
            "architecture": architecture,
            "image_size": image_size,
            "num_classes": NUM_CLASSES,
            "class_names": list(CLASS_NAMES),
            "class_to_idx": dict(CLASS_TO_IDX),
            "dropout": DEFAULT_TRAINING_CONFIG.dropout,
            "best_val_f1": best_val_f1,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "epochs_without_improvement": epochs_without_improvement,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
        }
        torch.save(last_payload, LAST_CHECKPOINT_PATH)
        _save_history_artifacts(history)
        gc.collect()

        if epochs_without_improvement >= patience:
            logger.info("Early stopping triggered after %d epochs without improvement.", patience)
            break

    total_seconds = round(time.perf_counter() - training_start, 2)
    summary = {
        "architecture": architecture,
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs_completed": len(history),
        "best_val_acc": round(best_val_acc, 5),
        "best_val_f1": round(best_val_f1, 5),
        "best_val_loss": round(best_val_loss, 5),
        "total_training_seconds": total_seconds,
        "best_checkpoint": str(BEST_MODEL_PATH),
    }
    logger.info("Training finished in %.2fs | Summary: %s", total_seconds, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train NeuroScan AI Brain MRI classifier on CPU.")
    parser.add_argument(
        "--architecture",
        type=str,
        default=DEFAULT_TRAINING_CONFIG.architecture,
        choices=list(DEFAULT_TRAINING_CONFIG.supported_architectures),
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAINING_CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAINING_CONFIG.batch_size)
    parser.add_argument("--img-size", type=int, default=DEFAULT_TRAINING_CONFIG.image_size)
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAINING_CONFIG.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_TRAINING_CONFIG.weight_decay)
    parser.add_argument("--patience", type=int, default=DEFAULT_TRAINING_CONFIG.early_stopping_patience)
    parser.add_argument(
        "--freeze-epochs", type=int, default=DEFAULT_TRAINING_CONFIG.freeze_backbone_epochs
    )
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable inverse-frequency class weights.")
    parser.add_argument("--resume", action="store_true", help="Resume from last_checkpoint.pt.")
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAINING_CONFIG.seed)
    args = parser.parse_args()

    try:
        summary = train_model(
            architecture=args.architecture,
            image_size=args.img_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            freeze_backbone_epochs=args.freeze_epochs,
            pretrained=not args.no_pretrained,
            use_class_weights=not args.no_class_weights,
            resume=args.resume,
            seed=args.seed,
        )
        print("\nTraining completed successfully:")
        print(json.dumps(summary, indent=2))
        return 0
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        print(f"\n[ERROR] {exc}")
        return 1
    except Exception as exc:
        logger.exception("Training failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
