"""Dataset inspection, validation, duplicate-aware splitting, and reporting script.

Run:
    python training/inspect_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    CLASS_DISPLAY_NAMES,
    CLASS_FOLDER_ALIASES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DATASET_CLASS_DIST_PNG,
    DATASET_INFO,
    DATASET_REPORT_JSON,
    DATASET_SAMPLES_GRID,
    DEDUP_REPORT_CSV_PATH,
    DEFAULT_TRAINING_CONFIG,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SPLITS_CSV_PATH,
)
from utils.logging_config import get_logger
from utils.reproducibility import set_seed
from utils.visualization import save_class_distribution_chart, save_sample_images_grid

logger = get_logger("inspect_dataset")


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash on a grayscale resized image."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):016x}"


def _extract_patient_id(filename: str) -> Optional[str]:
    """Attempt to extract an explicit patient ID if present in filename."""
    match = re.search(r"(?:patient|pid|subj)[_-]?(\d{2,})", filename, re.IGNORECASE)
    if match:
        return f"pid_{match.group(1)}"
    return None


def _normalize_class_folder(folder_name: str) -> Optional[str]:
    key = folder_name.strip().lower().replace("-", "_")
    return CLASS_FOLDER_ALIASES.get(key)


def discover_raw_images(raw_dir: Path) -> List[Tuple[Path, str, str]]:
    """Discover candidate image files mapped to canonical class names and original split."""
    discovered: List[Tuple[Path, str, str]] = []
    if not raw_dir.exists():
        return discovered

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            continue
        # Inspect parent folder(s) to find class name and optional Training/Testing folder
        rel_parts = path.relative_to(raw_dir).parts
        cls_name: Optional[str] = None
        orig_split = "unspecified"
        for part in reversed(rel_parts[:-1]):
            norm = _normalize_class_folder(part)
            if norm is not None and cls_name is None:
                cls_name = norm
            elif part.lower() in {"training", "train"}:
                orig_split = "Training"
            elif part.lower() in {"testing", "test"}:
                orig_split = "Testing"
        if cls_name is not None:
            discovered.append((path, cls_name, orig_split))
    return discovered


def _assign_group_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> pd.Series:
    """Assign train/val/test splits preserving group integrity and class balance."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-4):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    n_samples = len(df)
    if n_samples < 12:
        raise ValueError(f"Too few valid samples ({n_samples}) to form train/val/test splits.")

    groups = df["group_id"].to_numpy()
    y = df["class_idx"].to_numpy()

    # Cap n_folds by the smallest number of distinct groups in any class so every fold is valid
    min_class_groups = int(df.groupby("class_idx")["group_id"].nunique().min())
    n_folds = min(20, max(3, min_class_groups))
    if min_class_groups < 3:
        raise ValueError(
            f"Each class needs at least 3 distinct image groups to split into train/val/test (found {min_class_groups})."
        )
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_indices = np.zeros(n_samples, dtype=int)
    for fold_id, (_, test_idx) in enumerate(sgkf.split(np.zeros(n_samples), y, groups)):
        fold_indices[test_idx] = fold_id

    test_folds = max(1, round(test_ratio * n_folds))
    val_folds = max(1, round(val_ratio * n_folds))
    if test_folds + val_folds >= n_folds:
        test_folds = 1
        val_folds = 1

    split_labels = []
    for f_id in fold_indices:
        if f_id < test_folds:
            split_labels.append("test")
        elif f_id < test_folds + val_folds:
            split_labels.append("val")
        else:
            split_labels.append("train")

    return pd.Series(split_labels, index=df.index)


def inspect_and_split_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    splits_csv: Path = SPLITS_CSV_PATH,
    report_json: Path = DATASET_REPORT_JSON,
    seed: int = DEFAULT_TRAINING_CONFIG.seed,
    dedup_report_csv: Path = DEDUP_REPORT_CSV_PATH,
    class_dist_png: Path = DATASET_CLASS_DIST_PNG,
    samples_grid_png: Path = DATASET_SAMPLES_GRID,
) -> dict:
    """Inspect raw Brain MRI images, validate integrity, detect duplicates, and create splits."""
    set_seed(seed)
    logger.info("Inspecting dataset under: %s", raw_dir)

    candidates = discover_raw_images(raw_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No valid MRI dataset folders found in '{raw_dir}'.\n"
            "Expected 4 class directories (glioma, meningioma, pituitary, notumor) "
            "either directly under data/raw/ or inside Training/ and Testing/ subfolders.\n"
            f"Download from: {DATASET_INFO['url']}"
        )

    records: List[dict] = []
    corrupted: List[dict] = []
    format_counter: Counter[str] = Counter()
    mode_counter: Counter[str] = Counter()
    dim_counter: Counter[str] = Counter()
    widths: List[int] = []
    heights: List[int] = []
    samples_by_class: Dict[str, List[Path]] = defaultdict(list)

    for img_path, cls_name, orig_split in candidates:
        try:
            with Image.open(img_path) as opened:
                opened.verify()
            with Image.open(img_path) as opened:
                opened.load()
                fmt = (opened.format or img_path.suffix.lstrip(".")).upper()
                mode = opened.mode
                w, h = opened.size
                dhash = _compute_dhash(opened)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            corrupted.append({"path": str(img_path), "error": str(exc)})
            continue

        sha256 = _compute_sha256(img_path)
        patient_id = _extract_patient_id(img_path.name)
        group_id = patient_id if patient_id is not None else f"phash_{dhash}"

        format_counter[fmt] += 1
        mode_counter[mode] += 1
        dim_counter[f"{w}x{h}"] += 1
        widths.append(w)
        heights.append(h)

        if len(samples_by_class[cls_name]) < 4:
            samples_by_class[cls_name].append(img_path)

        try:
            rel_path = img_path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel_path = str(img_path)

        records.append(
            {
                "filepath": str(img_path),
                "relative_path": rel_path,
                "class_name": cls_name,
                "class_idx": CLASS_TO_IDX[cls_name],
                "original_split": orig_split,
                "width": w,
                "height": h,
                "format": fmt,
                "mode": mode,
                "sha256": sha256,
                "phash": dhash,
                "patient_id": patient_id or "",
                "group_id": group_id,
            }
        )

    if not records:
        raise RuntimeError(f"All {len(candidates)} discovered images failed integrity validation.")

    df = pd.DataFrame(records)

    # Duplicate & cross-label conflict analysis
    exact_dup_groups = df.groupby("sha256").filter(lambda g: len(g) > 1)
    phash_dup_groups = df.groupby("phash").filter(lambda g: len(g) > 1)
    exact_duplicate_extra_files = int(len(df) - df["sha256"].nunique())
    near_duplicate_extra_files = int(len(df) - df["phash"].nunique())

    cross_split_leakage_candidates = 0
    if "Training" in df["original_split"].values and "Testing" in df["original_split"].values:
        orig_splits_per_phash = df.groupby("phash")["original_split"].nunique()
        cross_split_leakage_candidates = int((orig_splits_per_phash > 1).sum())

    # Check if any phash group spans multiple classes (ambiguous labels)
    conflicting_groups = df.groupby("phash")["class_name"].nunique()
    conflicting_phash = set(conflicting_groups[conflicting_groups > 1].index)
    removed_conflicts = int(df["phash"].isin(conflicting_phash).sum())
    if conflicting_phash:
        logger.warning(
            "Removing %d images across %d perceptual-hash groups with conflicting class labels.",
            removed_conflicts,
            len(conflicting_phash),
        )
        df = df[~df["phash"].isin(conflicting_phash)].reset_index(drop=True)

    # Deduplicate exact byte-identical files before splitting to prevent bias
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
    exact_duplicates_removed = before_dedup - len(df)

    # Save duplicate report for transparency
    dedup_report_csv.parent.mkdir(parents=True, exist_ok=True)
    if not phash_dup_groups.empty:
        phash_dup_groups.sort_values("phash").to_csv(dedup_report_csv, index=False)

    # Perform duplicate-aware / patient-aware stratified split (70 / 15 / 15)
    df["split"] = _assign_group_stratified_splits(
        df,
        train_ratio=DEFAULT_TRAINING_CONFIG.train_ratio,
        val_ratio=DEFAULT_TRAINING_CONFIG.val_ratio,
        test_ratio=DEFAULT_TRAINING_CONFIG.test_ratio,
        seed=seed,
    )

    splits_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(splits_csv, index=False)

    # Verify zero group leakage across splits
    group_splits = df.groupby("group_id")["split"].nunique()
    leaked_groups = int((group_splits > 1).sum())

    # Aggregate statistics
    class_counts = {c: int((df["class_name"] == c).sum()) for c in CLASS_NAMES}
    total_valid = len(df)
    class_distribution_pct = {
        c: round((class_counts[c] / total_valid) * 100.0, 2) if total_valid else 0.0
        for c in CLASS_NAMES
    }

    split_counts: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        split_counts[sp] = {
            "total": int(len(sub)),
            "by_class": {c: int((sub["class_name"] == c).sum()) for c in CLASS_NAMES},
        }

    patient_ids_found = int((df["patient_id"] != "").sum())

    report = {
        "dataset_info": DATASET_INFO,
        "raw_directory": str(raw_dir),
        "splits_csv": str(splits_csv),
        "total_discovered_files": len(candidates),
        "corrupted_images_count": len(corrupted),
        "corrupted_images": corrupted[:50],
        "exact_duplicates_detected": exact_duplicate_extra_files,
        "exact_duplicates_removed": exact_duplicates_removed,
        "near_duplicate_images_extra": near_duplicate_extra_files,
        "cross_original_split_duplicate_groups": cross_split_leakage_candidates,
        "conflicting_label_images_removed": removed_conflicts,
        "total_valid_images": total_valid,
        "images_per_class": class_counts,
        "class_distribution_percent": class_distribution_pct,
        "display_names": CLASS_DISPLAY_NAMES,
        "split_strategy": (
            "Patient-level StratifiedGroupKFold"
            if patient_ids_found == total_valid
            else "Perceptual-hash (dHash) group-aware StratifiedGroupKFold (70% train / 15% val / 15% test)"
        ),
        "patient_identifiers_found": patient_ids_found,
        "leaked_groups_across_splits": leaked_groups,
        "split_counts": split_counts,
        "image_formats": dict(format_counter),
        "image_color_modes": dict(mode_counter),
        "dimensions_summary": {
            "min_width": int(min(widths)),
            "max_width": int(max(widths)),
            "mean_width": round(float(np.mean(widths)), 1),
            "min_height": int(min(heights)),
            "max_height": int(max(heights)),
            "mean_height": round(float(np.mean(heights)), 1),
            "top_resolutions": dict(dim_counter.most_common(10)),
        },
        "limitations": [
            "Public Kaggle MRI releases do not provide verified patient identifiers across all slices; "
            "near-duplicate perceptual hash grouping mitigates slice leakage, but multiple distinct slices "
            "from the same scan may still exist if visually dissimilar.",
            "The dataset aggregates multiple heterogeneous public sources (Figshare, SARTAJ, Br35H) "
            "with varying image resolutions, contrast windowing, and scanner protocols.",
            "2D slice-level MRI classification lacks 3D volumetric context and clinical patient history.",
            "Original Kaggle Testing/Training directories can share near-duplicates; therefore NeuroScan AI "
            "performs exact deduplication and group-aware re-splitting with a strictly isolated test partition.",
        ],
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_class_distribution_chart(class_counts, class_dist_png)
    save_sample_images_grid(samples_by_class, samples_grid_png, samples_per_class=3)

    logger.info("Dataset inspection complete: %d valid images saved to %s", total_valid, splits_csv)
    logger.info("Validation report written to: %s", report_json)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Brain MRI dataset and create reproducible splits.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Path to raw MRI dataset root.")
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAINING_CONFIG.seed, help="Random seed.")
    args = parser.parse_args()

    try:
        report = inspect_and_split_dataset(raw_dir=args.raw_dir, seed=args.seed)
        print(f"\nTotal valid images: {report['total_valid_images']}")
        print("Images per class:", report["images_per_class"])
        print("Split counts:", {k: v["total"] for k, v in report["split_counts"].items()})
        print(f"Report saved to: {DATASET_REPORT_JSON}")
        return 0
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        print("\n[DATASET NOT FOUND]")
        print(exc)
        print("\nLocal setup instructions:")
        print(f"1. Download the dataset from {DATASET_INFO['url']}")
        print(f"2. Extract Training/ and Testing/ (or the 4 class folders) into: {args.raw_dir}")
        print("3. Re-run: python training/inspect_dataset.py")
        return 1
    except Exception as exc:
        logger.exception("Dataset inspection failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
