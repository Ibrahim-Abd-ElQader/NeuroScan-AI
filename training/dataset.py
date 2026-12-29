"""Memory-efficient PyTorch Dataset and DataLoader factory for Brain MRI splits."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import CLASS_NAMES, CLASS_TO_IDX, PROJECT_ROOT, SPLITS_CSV_PATH
from training.transforms import get_eval_transforms, get_train_transforms, load_rgb_image


class BrainMRIDataset(Dataset):
    """Lazy-loading PyTorch Dataset backed by a split CSV manifest.

    Reads one image from disk per __getitem__ call so the full dataset
    is never loaded into system RAM.
    """

    def __init__(
        self,
        splits_csv: Path = SPLITS_CSV_PATH,
        split: str = "train",
        transform: Optional[Callable] = None,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
        if not Path(splits_csv).exists():
            raise FileNotFoundError(
                f"Splits manifest not found at {splits_csv}. "
                "Run 'python training/inspect_dataset.py' first."
            )

        df = pd.read_csv(splits_csv)
        required_cols = {"relative_path", "class_name", "split"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"Splits CSV is missing required columns: {sorted(missing_cols)}")

        subset = df[df["split"] == split].reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"No samples found for split='{split}' in {splits_csv}.")

        self.project_root = Path(project_root)
        self.split = split
        self.transform = transform
        self.samples: list[Tuple[Path, int]] = []

        for _, row in subset.iterrows():
            rel_path = Path(str(row["relative_path"]))
            abs_path = rel_path if rel_path.is_absolute() else (self.project_root / rel_path)
            cls_name = str(row["class_name"])
            if cls_name not in CLASS_TO_IDX:
                raise ValueError(f"Unknown class '{cls_name}' in {splits_csv}.")
            self.samples.append((abs_path, CLASS_TO_IDX[cls_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = load_rgb_image(img_path)
        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = get_eval_transforms()(image)
        return tensor, label

    def get_class_counts(self) -> dict[str, int]:
        """Return sample counts per canonical class in this split."""
        counts = {cls_name: 0 for cls_name in CLASS_NAMES}
        for _, label in self.samples:
            counts[CLASS_NAMES[label]] += 1
        return counts

    def compute_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency balanced class weights for CrossEntropyLoss."""
        counts = np.array([self.get_class_counts()[c] for c in CLASS_NAMES], dtype=np.float64)
        counts = np.maximum(counts, 1.0)
        total = counts.sum()
        weights = total / (len(CLASS_NAMES) * counts)
        return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    splits_csv: Path = SPLITS_CSV_PATH,
    image_size: int = 224,
    batch_size: int = 8,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, BrainMRIDataset]:
    """Create train, validation, and test DataLoaders with Windows-safe settings."""
    train_ds = BrainMRIDataset(
        splits_csv=splits_csv,
        split="train",
        transform=get_train_transforms(image_size=image_size),
    )
    val_ds = BrainMRIDataset(
        splits_csv=splits_csv,
        split="val",
        transform=get_eval_transforms(image_size=image_size),
    )
    test_ds = BrainMRIDataset(
        splits_csv=splits_csv,
        split="test",
        transform=get_eval_transforms(image_size=image_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, train_ds
