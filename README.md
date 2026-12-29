# NeuroScan AI

**An Explainable Deep Learning Platform for Brain Tumor MRI Classification**

NeuroScan AI is an educational and research medical imaging platform that classifies 2D Brain MRI scans into four categories (**Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**) using CPU-optimized PyTorch transfer learning (**MobileNetV3-Small**), leakage-safe dataset splitting, quantitative evaluation, and **Grad-CAM** visual explanations inside a six-page **Streamlit** web dashboard.

> **Medical Disclaimer:** This tool is intended for educational and research purposes only. It is not a substitute for professional medical diagnosis or clinical evaluation.

---

## Key Features

- **CPU-Only & 8 GB RAM Friendly:** Built for Windows laptops without a dedicated GPU (e.g., AMD Ryzen 5 5625U, 8 GB RAM). Streams images lazily from disk (`num_workers=0`, default `batch_size=8`), monitors RSS memory and epoch duration, supports early stopping, and saves/resumes checkpoints cleanly.
- **Leakage-Safe Dataset Pipeline:** Validates image integrity, detects corrupted files, removes exact SHA-256 duplicates, identifies near-duplicate perceptual-hash (`dHash`) groups across raw folders, and creates reproducible group-stratified `train` (70%), `val` (15%), and `test` (15%) splits.
- **Transfer Learning Architecture:** Pretrained ImageNet `mobilenet_v3_small` (and optional `resnet18` baseline) with staged backbone freezing/fine-tuning, AdamW optimizer, `ReduceLROnPlateau` scheduler, and balanced `CrossEntropyLoss`.
- **Comprehensive Independent Evaluation:** Computes Accuracy, Precision, Recall/Sensitivity, Specificity, Macro/Weighted F1-score, One-vs-Rest ROC-AUC, Confusion Matrix, false negatives, and exports JSON, CSV, and PNG charts.
- **Explainable AI (Grad-CAM):** Extracts activations and gradients from the final convolutional block to generate heatmaps, overlays, peak attention regions, and plain-language explanations.
- **Interactive 6-Page Dashboard:** Overview, MRI Analysis, Explainable AI, Model Performance, Dataset Explorer, and About.

---

## Project Structure

```text
NeuroScan-AI/
├── app.py                        # Streamlit multipage entry point
├── config.py                     # Central paths (D: drive safe), hyperparameters, constants
├── requirements.txt              # Python dependencies (CPU-only PyTorch + Streamlit)
├── .streamlit/config.toml        # Medical AI light + dark-navy sidebar theme
├── models/
│   ├── architecture.py           # MobileNetV3-Small & ResNet18 builders + Grad-CAM layer lookup
│   └── checkpoints/              # Saved best_model.pt & last_checkpoint.pt
├── training/
│   ├── download_dataset.py       # Optional Kaggle dataset download helper
│   ├── inspect_dataset.py        # Integrity check, deduplication, group-stratified splitting
│   ├── transforms.py             # Safe image validation, training augmentations, eval transforms
│   ├── dataset.py                # Lazy disk-backed PyTorch Dataset & Windows DataLoader
│   ├── train.py                  # CPU training loop with early stopping & checkpoint resume
│   └── evaluate.py               # Held-out test evaluation & report/plot export
├── inference/
│   └── predictor.py              # Reusable single-image inference engine (torch.inference_mode)
├── explainability/
│   └── gradcam.py                # PyTorch Grad-CAM heatmap, overlay, and region summary
├── dashboard/
│   ├── components/               # Cached resource/data loaders & shared UI blocks
│   └── pages/                    # 6 modular Streamlit pages
├── utils/
│   ├── logging_config.py         # Structured file + console logging
│   ├── metrics.py                # Confusion matrix, sensitivity, specificity, F1, ROC-AUC
│   ├── reproducibility.py        # Deterministic seed & CPU device helpers
│   └── visualization.py          # Matplotlib static charts & Plotly interactive figures
├── tests/                        # Pytest unit, pipeline, Grad-CAM, and AppTest UI tests
├── data/
│   ├── raw/                      # Raw Kaggle MRI folders
│   └── processed/                # splits.csv & duplicates_report.csv
└── outputs/
    ├── metrics/                  # evaluation_metrics.json, CSVs, training_history
    ├── graphs/                   # Static PNG charts
    └── reports/                  # dataset_report.json
```

---

## Windows PowerShell Setup & Launch Commands

Run all commands from the project root (`NeuroScan-AI`):

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 1. Place or Download Dataset

Place the Kaggle **Brain Tumor MRI Dataset** (`masoudnickparvar/brain-tumor-mri-dataset`) under `data\raw\` (either `Training/` and `Testing/` folders or the 4 class folders `glioma`, `meningioma`, `pituitary`, `notumor`), or run the download helper:

```powershell
python training/download_dataset.py
```

### 2. Inspect Dataset & Create Splits

```powershell
python training/inspect_dataset.py
```

### 3. Train the Model (CPU-Only)

```powershell
python training/train.py
```

Configurable options (examples):

```powershell
python training/train.py --epochs 10 --batch-size 8 --img-size 224
python training/train.py --resume
```

### 4. Evaluate on the Isolated Test Split

```powershell
python training/evaluate.py
```

### 5. Run Automated Tests

```powershell
pytest -v
```

### 6. Launch the Streamlit Web Dashboard

```powershell
streamlit run app.py
```

---

## Dataset & Limitations

- **Source:** [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Masoud Nickparvar; CC0: Public Domain — verify license terms on Kaggle before redistribution).
- **Known Limitations:**
  - Public Kaggle releases do not include verified patient IDs across all slices. Perceptual-hash (`dHash`) group-aware splitting prevents exact and near-duplicate leakage across splits, though visually distinct slices from the same subject could still occur.
  - Combines multiple public MRI cohorts (Figshare, SARTAJ, Br35H) with heterogeneous resolution and contrast windowing.
  - 2D slice-level classification lacks 3D volumetric MRI context and clinical history.
  - Grad-CAM produces coarse spatial heatmaps from final convolutional features, not clinical tumor segmentations.
  - Intended strictly for educational and research exploration, not clinical diagnosis.
