"""Tests for NeuroScan AI dataset inspection, validation, and PyTorch Dataset."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config import CLASS_NAMES
from training.dataset import BrainMRIDataset, create_dataloaders
from training.inspect_dataset import inspect_and_split_dataset
from training.transforms import (
    InvalidImageError,
    get_eval_transforms,
    get_train_transforms,
    load_rgb_image,
    validate_image_extension,
)


def _save_synthetic_mri(path: Path, size: tuple[int, int] = (128, 128), seed_val: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_val)
    arr = rng.integers(0, 255, size=(size[1], size[0]), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    img.save(path, format="JPEG")


def test_validate_image_extension():
    assert validate_image_extension("scan.jpg") == ".jpg"
    assert validate_image_extension("SCAN.JPEG") == ".jpeg"
    assert validate_image_extension("slice.png") == ".png"

    with pytest.raises(InvalidImageError):
        validate_image_extension("notes.txt")
    with pytest.raises(InvalidImageError):
        validate_image_extension("scan.bmp")
    with pytest.raises(InvalidImageError):
        validate_image_extension("no_extension")


def test_load_rgb_image_valid_and_corrupted(tmp_path: Path):
    valid_path = tmp_path / "valid.png"
    arr = np.full((64, 64), 120, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(valid_path, format="PNG")

    loaded = load_rgb_image(valid_path)
    assert loaded.mode == "RGB"
    assert loaded.size == (64, 64)

    # Bytes upload
    buf = BytesIO()
    loaded.save(buf, format="JPEG")
    from_bytes = load_rgb_image(buf.getvalue(), filename="upload.jpg")
    assert from_bytes.mode == "RGB"

    # Corrupted bytes
    with pytest.raises(InvalidImageError):
        load_rgb_image(b"not-a-valid-image", filename="bad.jpg")

    # Empty bytes
    with pytest.raises(InvalidImageError):
        load_rgb_image(b"", filename="empty.png")

    # Corrupted file on disk
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"\xff\xd8\xff\xe0corrupted")
    with pytest.raises(InvalidImageError):
        load_rgb_image(bad_file)


def test_transforms_output_shape():
    img = Image.new("RGB", (300, 250), color=(100, 120, 140))
    train_t = get_train_transforms(image_size=160)(img)
    eval_t = get_eval_transforms(image_size=224)(img)
    assert train_t.shape == (3, 160, 160)
    assert eval_t.shape == (3, 224, 224)


def test_inspect_and_split_dataset_duplicate_and_corruption_handling(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    # Create 6 distinct images per class = 24 valid images + 1 exact duplicate + 1 corrupted file
    seed = 100
    for cls_name in CLASS_NAMES:
        for i in range(6):
            _save_synthetic_mri(raw_dir / "Training" / cls_name / f"{cls_name}_{i}.jpg", seed_val=seed)
            seed += 1

    # Add exact duplicate across Testing folder
    dup_src = raw_dir / "Training" / "glioma" / "glioma_0.jpg"
    dup_dst = raw_dir / "Testing" / "glioma" / "glioma_0_dup.jpg"
    dup_dst.parent.mkdir(parents=True, exist_ok=True)
    dup_dst.write_bytes(dup_src.read_bytes())

    # Add corrupted image
    corrupt_path = raw_dir / "Testing" / "notumor" / "corrupt.jpg"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"corrupt_payload")

    splits_csv = tmp_path / "processed" / "splits.csv"
    report_json = tmp_path / "reports" / "dataset_report.json"

    report = inspect_and_split_dataset(
        raw_dir=raw_dir,
        splits_csv=splits_csv,
        report_json=report_json,
        seed=42,
        dedup_report_csv=tmp_path / "processed" / "duplicates_report.csv",
        class_dist_png=tmp_path / "graphs" / "dataset_class_distribution.png",
        samples_grid_png=tmp_path / "graphs" / "dataset_samples.png",
    )

    assert report["corrupted_images_count"] == 1
    assert report["exact_duplicates_removed"] == 1
    assert report["total_valid_images"] == 24
    assert report["leaked_groups_across_splits"] == 0
    assert splits_csv.exists()
    assert report_json.exists()

    train_loader, val_loader, test_loader, train_ds = create_dataloaders(
        splits_csv=splits_csv,
        image_size=160,
        batch_size=4,
        num_workers=0,
    )
    assert len(train_ds) > 0
    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape[1:] == (3, 160, 160)
    assert batch_y.ndim == 1
    assert len(val_loader.dataset) > 0
    assert len(test_loader.dataset) > 0
