"""Optional dataset download helper for NeuroScan AI.

Attempts to fetch the public Kaggle Brain Tumor MRI Dataset
(masoudnickparvar/brain-tumor-mri-dataset) directly into D:\\...\\data\\raw
without touching the C: drive. If Kaggle requires authentication, clear
manual setup instructions are printed.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from config import DATASET_INFO, RAW_DATA_DIR, TMP_DIR
from utils.logging_config import get_logger

logger = get_logger("download_dataset")

KAGGLE_DIRECT_ZIP_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset"
)


def download_kaggle_dataset(target_dir: Path = RAW_DATA_DIR) -> bool:
    """Download and extract the Kaggle Brain Tumor MRI dataset into target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = TMP_DIR / "brain-tumor-mri-dataset.zip"

    logger.info("Attempting download from %s ...", KAGGLE_DIRECT_ZIP_URL)
    req = urllib.request.Request(
        KAGGLE_DIRECT_ZIP_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            content_type = resp.headers.get("Content-Type", "")
            if "zip" not in content_type.lower() and "octet-stream" not in content_type.lower():
                logger.warning("Unexpected content type (%s); Kaggle may require login.", content_type)
            with open(archive_path, "wb") as out_file:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_file.write(chunk)
    except urllib.error.HTTPError as exc:
        logger.error("HTTP error %s while downloading dataset: %s", exc.code, exc.reason)
        return False
    except Exception as exc:
        logger.error("Dataset download failed: %s", exc)
        return False

    if not zipfile.is_zipfile(archive_path):
        logger.error("Downloaded file is not a valid ZIP archive (Kaggle authentication may be required).")
        archive_path.unlink(missing_ok=True)
        return False

    logger.info("Extracting archive into %s ...", target_dir)
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(target_dir)

    archive_path.unlink(missing_ok=True)
    logger.info("Dataset extracted successfully into %s", target_dir)
    return True


def main() -> int:
    ok = download_kaggle_dataset()
    if ok:
        print(f"Dataset downloaded and extracted to: {RAW_DATA_DIR}")
        print("Next step: python training/inspect_dataset.py")
        return 0

    print("\nAutomatic Kaggle download unavailable or requires authentication.")
    print("Manual placement instructions:")
    print(f"1. Visit: {DATASET_INFO['url']}")
    print("2. Download the dataset ZIP archive directly to your D: drive.")
    print(f"3. Extract 'Training' and 'Testing' folders into: {RAW_DATA_DIR}")
    print("4. Run: python training/inspect_dataset.py")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
