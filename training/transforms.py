"""Image preprocessing, training-only augmentations, and safe image loading."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Tuple, Union

from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from config import ALLOWED_IMAGE_EXTENSIONS, IMAGENET_MEAN, IMAGENET_STD

ImageSource = Union[str, Path, bytes, BinaryIO, Image.Image]


class InvalidImageError(ValueError):
    """Raised when an uploaded or local image is invalid, unsupported, or corrupted."""


def validate_image_extension(filename: str) -> str:
    """Validate that the filename has an allowed MRI image extension."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(ALLOWED_IMAGE_EXTENSIONS)
        raise InvalidImageError(
            f"Unsupported image extension '{ext or 'none'}'. Allowed formats: {allowed}."
        )
    return ext


def load_rgb_image(source: ImageSource, filename: str | None = None) -> Image.Image:
    """Load, validate, orientation-correct, and convert an MRI image to RGB.

    Supports file paths, raw bytes, binary streams, or PIL Image instances.
    Raises InvalidImageError on missing files, bad extensions, or corrupted payloads.
    """
    if filename is not None:
        validate_image_extension(filename)

    if isinstance(source, Image.Image):
        img = source.copy()
        img.load()
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise InvalidImageError(f"Image file not found: {path}")
        validate_image_extension(path.name)
        try:
            with Image.open(path) as opened:
                opened.verify()
            with Image.open(path) as opened:
                opened.load()
                img = opened.copy()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError(f"Corrupted or unreadable image '{path.name}': {exc}") from exc
    elif isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise InvalidImageError("Uploaded image file is empty.")
        try:
            with Image.open(BytesIO(source)) as opened:
                opened.verify()
            with Image.open(BytesIO(source)) as opened:
                opened.load()
                img = opened.copy()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError(f"Corrupted or unreadable image bytes: {exc}") from exc
    elif hasattr(source, "read"):
        raw = source.read()
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except Exception:
                pass
        return load_rgb_image(raw, filename=filename)
    else:
        raise InvalidImageError(f"Unsupported image input type: {type(source).__name__}")

    img = ImageOps.exif_transpose(img)
    if img.width < 16 or img.height < 16:
        raise InvalidImageError(
            f"Image dimensions ({img.width}x{img.height}) are too small for MRI classification."
        )
    return img.convert("RGB")


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Return training-only transforms with conservative, anatomically safe augmentations.

    Augmentations chosen:
    - Small rotation (+/- 12 deg): accounts for minor head tilt during MRI acquisition.
    - Horizontal flip (p=0.5): justified by approximate left-right brain symmetry;
      vertical flips are intentionally excluded to preserve superior-inferior orientation.
    - Mild affine translation (5%) and scale (0.95-1.05): simulates FOV framing variance.
    - Mild brightness/contrast jitter (0.15): simulates scanner intensity differences.
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.RandomRotation(degrees=12),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Return deterministic transforms used identically for validation, testing, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_preprocessing_summary(image_size: int = 224) -> dict[str, object]:
    """Return human-readable metadata describing preprocessing and augmentation settings."""
    return {
        "image_size": [image_size, image_size],
        "color_mode": "RGB (grayscale MRI channels replicated for ImageNet backbone)",
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
        "train_augmentations": [
            "Resize to target resolution with antialiasing",
            "RandomRotation(+/- 12 degrees)",
            "RandomHorizontalFlip(p=0.5) [anatomically symmetric left-right axis only]",
            "RandomAffine(translate=5%, scale=0.95-1.05)",
            "ColorJitter(brightness=0.15, contrast=0.15)",
        ],
        "eval_inference_pipeline": [
            "EXIF orientation correction",
            "Convert to RGB",
            f"Resize to ({image_size}, {image_size}) with antialiasing",
            "Scale pixel values to [0, 1] and normalize with ImageNet mean/std",
        ],
    }
