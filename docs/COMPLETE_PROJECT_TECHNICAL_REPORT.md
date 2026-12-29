# NeuroScan AI
## Complete Project Technical Report

**System:** Explainable deep learning for four-class brain MRI slice classification  
**Review basis:** Source tree, local data/index artifacts, model checkpoints, evaluation/training outputs, and the supplied test-session log  
**Assessment date:** 29 December 2026  
**Intended audience:** Software engineers, ML practitioners, reviewers, and maintainers

> **Medical safety statement.** NeuroScan AI is an educational and research prototype. It is not a medical device and must not be used to diagnose, triage, or guide patient care.

## Contents

1. Executive Summary
2. Project Overview
3. Problem Statement and Objectives
4. System Architecture
5. Technologies and Tools
6. Project Directory Structure
7. Detailed Module Analysis
8. Algorithms and Core Implementation
9. AI and Machine Learning Components
10. Dataset and Data Processing Analysis
11. Application Workflow and Data Flow
12. Security Architecture and Analysis
13. Database and Storage
14. User Interface and Features
15. Testing and Evaluation
16. Performance Analysis
17. Technical Strengths
18. Limitations and Identified Issues
19. Recommendations and Future Improvements
20. Installation and Execution Guide
21. Conclusion
22. Glossary
23. References and Technical Sources

## 1. Executive Summary

NeuroScan AI is a local Python application that classifies a single 2D brain MRI image into Glioma, Meningioma, Pituitary, or No Tumor. The user interface is a six-page Streamlit application. PyTorch and torchvision provide a MobileNetV3-Small transfer-learning model, CPU inference and training utilities. The project also contains an optional ResNet18 implementation, a dataset integrity/splitting pipeline, test-set metrics and Grad-CAM visualizations.

The repository is more than a UI mock-up: the inspected workspace contains the raw image corpus, an indexed 7,006-row split manifest, three checkpoint files, training history, and evaluation exports. The primary evaluation artifact reports 1,052 test images, 97.34% accuracy, 97.35% macro F1, 0.9969 macro one-vs-rest ROC-AUC, and 22 false negatives among tumor classes. These are recorded project results, not independent clinical validation. A separate horizontal-flip test-time-augmentation artifact records 97.15% accuracy and 24 tumor-class false negatives. The report treats each artifact as a recorded experiment and does not present the values as a guarantee of future performance.

The strongest engineering elements are modular separation of training, inference, explanations and UI; local configurable paths; image validation; exact and perceptual duplicate handling; class-balanced training; and structured metrics. The principal risks are clinical/domain limitations, incomplete patient-level independence, no authentication or deployment hardening, reliance on unpinned dependencies, and a test-session log showing collection failures (`ModuleNotFoundError: config` in four modules). No tests were run for this report.

## 2. Project Overview

### 2.1 Purpose

The implementation demonstrates an explainable image-classification workflow for brain MRI slices. It accepts JPG/JPEG/PNG images, converts them to RGB, resizes and normalizes them, predicts four classes, and can produce a Grad-CAM heatmap and overlay. Dataset, training and evaluation artifacts are displayed when available. The dashboard itself does not expose a REST API or database service.

### 2.2 Problem addressed

The project addresses a learning and research problem: making a compact image classifier and its supporting pipeline accessible on CPU-oriented Windows computers. It aims to make predictions, model behavior, dataset splits and evaluation metrics inspectable through one local web interface. It does not establish that the classifier is suitable for clinical use.

### 2.3 Objectives evidenced in implementation

- Map four canonical labels to stable class indices.
- Discover and validate image files and record metadata.
- Use SHA-256 and 64-bit difference hashes to identify duplicates and groups.
- Create reproducible, group-aware train/validation/test manifests.
- Fine-tune pretrained MobileNetV3-Small, with ResNet18 available as an alternative.
- Export training history, classification metrics, confusion matrices, ROC data and charts.
- Provide single-image CPU inference and class activation visualization.
- Present workflow and artifacts in a modular Streamlit dashboard.

## 3. Problem Statement and Objectives

The input is a 2D image rather than a full MRI volume. The output is one of four mutually exclusive labels and associated softmax scores. The system’s development objective is to classify images from the supplied public dataset; the source does not include clinical protocols, patient records, DICOM volume support, segmentation masks, or prospective clinical validation. Its explanatory objective is limited to showing a coarse activation map generated from the selected CNN layer.

## 4. System Architecture

### 4.1 Component view

```text
Raw MRI folders ──> inspect_dataset.py ──> splits.csv + reports
                           │
                           v
                  BrainMRIDataset / transforms
                           │
                           v
                 train.py ──> checkpoints + history
                           │
                           v
                 evaluate.py ──> metrics / charts

Browser ──> Streamlit app.py ──> dashboard pages/components
                                    │
               uploaded image ─────┼──> MRIPredictor ──> MobileNet/ResNet checkpoint
                                    └──> GradCAM ──> heatmap and overlay
       saved JSON/CSV/PNG artifacts ──> overview, dataset and performance pages
```

### 4.2 Runtime boundaries and communication

The application is a single-process Streamlit program. `app.py` registers page objects and shared session-state values. Each page imports shared components and reads the filesystem artifacts through `dashboard/components/data_loader.py`. Model inference is in-process through `MRIPredictor`; there is no separate model server. `GradCAM` shares the predictor’s re-entrant lock so model forward/backward operations do not overlap ordinary prediction on the same model. Data communication between pipeline stages is primarily via CSV, JSON, PNG and PyTorch checkpoint files.

### 4.3 Architectural observations

The project uses a practical layered layout: configuration, training pipeline, model construction, inference, explanation, UI and utilities. The application is local-first and artifact-oriented. There is no database, message broker, external API integration, user/account subsystem, or production deployment manifest. The report does not infer features from directory names alone; the behavior described below follows implementation and present artifacts.

## 5. Technologies and Tools

| Technology | Role evidenced by code |
|---|---|
| Python 3.12 (recorded in supplied test log) | Application, pipelines and utilities |
| Streamlit | Multipage browser UI, caching, session state, upload widgets and charts |
| PyTorch / torchvision | CNN construction, transfer learning, datasets, training, inference and hooks |
| MobileNetV3-Small | Default compact classification backbone |
| ResNet18 | Optional supported baseline architecture |
| Pillow / NumPy | Image decoding, RGB conversion, array operations and heatmaps |
| pandas | Split/metric CSV data access and transformation |
| scikit-learn | StratifiedGroupKFold and classification/ROC metrics |
| Matplotlib / Plotly | Static reports and interactive dashboard charts |
| psutil | Process/system memory measurements during training |
| tqdm | Training progress display |
| pytest | Test suite framework; recorded collection log is unsuccessful |

`requirements.txt` uses lower-bound versions rather than a lockfile. It includes a PyTorch CPU extra index and broad version constraints. Actual resolved versions are not comprehensively captured in a lockfile; current reproducibility across environments is therefore not guaranteed.

## 6. Project Directory Structure

```text
NeuroScan-AI/
├── app.py, config.py, requirements.txt
├── dashboard/                 # Theme, shared loaders/UI, six page modules
├── data/raw/                  # Training and Testing class directories
├── data/processed/            # splits.csv and duplicates_report.csv
├── explainability/            # Grad-CAM implementation
├── inference/                 # Single-image prediction wrapper
├── models/                    # Model builders and checkpoint files
├── outputs/                   # JSON/CSV metrics, charts, dataset report, logs
├── tests/                     # Five pytest modules
├── training/                  # Download, inspect, transform, dataset, train, evaluate
├── utils/                     # Metrics, logging, reproducibility and charts
├── README.md, PROJECT_REPORT.md, full_project_review.txt
└── docs/                      # This report
```

The source review excluded generated `.venv`, `.cache`, `.tmp`, `__pycache__`, and `.pytest_cache` internals. The raw MRI corpus was summarized by folder/manifest rather than described file by file. Checkpoint binaries were inspected for existence, size and their recorded metadata through the generated artifacts; their tensor weights were not independently retrained or clinically validated.

## 7. Detailed Module Analysis

### 7.1 Entry point and configuration

`app.py` adds the project root to `sys.path`, imports configuration (which creates project-local directories and assigns cache/temp environment defaults), applies the UI theme, initializes three session-state values, defines six page routes, renders a custom header/navigation and runs the selected page. `config.py` centralizes project-relative locations, class names, folder aliases, ImageNet normalization, medical disclaimer, dataset metadata and a frozen `TrainingConfig`. Defaults include 224-pixel input, batch size 8, zero DataLoader workers, 15 epochs, learning rate 3e-4, weight decay 1e-4, patience 5, dropout 0.2, two frozen-backbone epochs, seed 42 and a 70/15/15 target split.

### 7.2 Model construction

`models/architecture.py` replaces the classifier head on torchvision MobileNetV3-Small with a linear layer, Hardswish, dropout and four-class output layer. For ResNet18 it replaces `fc` with dropout and a class-output linear layer. It provides parameter counts, freeze/unfreeze helpers and architecture-specific Grad-CAM layer selection. The checkpointed model reports 1,521,956 parameters. The artifact indicates 594,948 trainable parameters during epoch 1 and all 1,521,956 from epoch 2 onward, consistent with staged fine-tuning.

### 7.3 Dataset and preprocessing

`training/inspect_dataset.py` discovers supported files under raw folders, normalizes aliases, opens images to check integrity, records dimensions/format/mode, computes file SHA-256 and dHash, detects conflicts, groups files and assigns splits with `StratifiedGroupKFold`. It writes a CSV manifest, duplicate report, dataset JSON and static charts. `training/transforms.py` validates filename extension, loads from path or bytes, converts to RGB, and applies training/evaluation transforms. The evaluation path uses resize, tensor conversion and ImageNet normalization; training adds configured geometric/color augmentation. `training/dataset.py` loads split rows lazily from disk, maps labels to indices, computes inverse-frequency weights and creates DataLoaders with CPU-conscious worker settings.

### 7.4 Training and evaluation

`training/train.py` implements train/evaluation epochs, weighted cross-entropy, AdamW, `ReduceLROnPlateau`, staged backbone unfreezing, early stopping, memory/timing capture, history export and best/last checkpoint persistence. Resume loads model, optimizer and scheduler states with `weights_only=True`. CLI flags expose architecture, epochs, batch size, image size, learning rate, weight decay, patience, pretrained weights, class weighting, resume and seed. `training/evaluate.py` loads the selected checkpoint, predicts on the manifest’s test partition, computes metrics and exports JSON/CSV/PNG artifacts. Optional horizontal-flip TTA averages original and flipped probabilities; the separately stored TTA result is not the default evaluation artifact.

### 7.5 Prediction and explainability

`inference/predictor.py` validates/loads the image, applies evaluation transforms, constructs the checkpoint-specified architecture, loads state with `weights_only=True`, switches to eval mode and runs a softmax under `torch.inference_mode()`. Results include class labels, per-class probabilities, timing, source dimensions, model input size, architecture and checkpoint epoch. `explainability/gradcam.py` hooks the selected convolutional layer, runs a differentiable forward/backward pass for the predicted or requested class, averages gradients spatially into channel weights, applies ReLU, upsamples and normalizes the map, and blends it with the original. Its quadrant/high-activation summary is a heuristic description of the map, not a tumor boundary or causal explanation.

### 7.6 Dashboard and utilities

`dashboard/components/data_loader.py` caches a predictor and JSON/CSV artifacts, keyed by file modification time. `ui_blocks.py` displays the medical disclaimer, absent-artifact instructions and readiness badges. Page modules implement Overview, MRI Analysis, Explainable AI, Performance, Dataset Explorer and About. `dashboard/theme.py` injects CSS; `i18n.py` contains localization text. `utils/metrics.py` computes confusion matrix, per-class precision/recall/specificity/F1, one-vs-rest ROC-AUC and false-negative totals. `utils/reproducibility.py` seeds Python/NumPy/PyTorch and selects CPU. `logging_config.py` writes console and local file logs. `visualization.py` creates Matplotlib and Plotly figures.

### 7.7 Dataset downloader

`training/download_dataset.py` is an optional URL-based Kaggle archive downloader. It uses `urllib.request` and an archive file in the target area. This is an outbound network operation initiated by the user; the application itself does not require a remote prediction service. The downloader and dataset license/source claims should be checked against the current upstream dataset terms before redistribution.

## 8. Algorithms and Core Implementation

### 8.1 Duplicate grouping and split strategy

The dataset inspector first records exact SHA-256 hashes and perceptual dHashes. It removes exact duplicates and excludes perceptual-hash groups spanning multiple labels as ambiguous. Remaining images sharing dHash receive a common group, then `StratifiedGroupKFold` is used to keep each group within one partition while approximating class balance. The saved report records zero group leakage across the final partitions. dHash is a coarse visual similarity heuristic; it cannot establish patient identity or prevent leakage from visually different slices of the same patient.

### 8.2 Training

The training loop optimizes weighted multiclass cross-entropy. AdamW applies decoupled weight decay; a validation-loss scheduler halves the learning rate after configured plateaus. The feature extractor is initially frozen, then unfrozen for fine-tuning. Best validation checkpoints and resumable last checkpoints are saved. Training history records loss, accuracy, macro-F1, learning rate, elapsed time, parameter counts, RSS and system RAM percentage. No independent reproduction of training was performed for this report.

### 8.3 Grad-CAM

For class score `yᶜ`, Grad-CAM calculates channel weights by global-average-pooling gradients with respect to final-layer feature maps. It computes `ReLU(Σₖ αₖᶜ Aₖ)`, interpolates to the source image dimensions and overlays a color map. This provides a coarse view of feature activation relevant to a chosen output class. It does not validate model correctness or show a clinically verified lesion segmentation.

## 9. AI and Machine Learning Components

| Model | Purpose | Status in project |
|---|---|---|
| MobileNetV3-Small | Default four-class MRI slice classifier | Checkpoints and evaluation artifacts present |
| ResNet18 | Optional alternative/baseline | Builder and selection support present; no separate verified result artifact identified |
| Grad-CAM | Post-hoc spatial activation visualization | Implemented for both supported CNN families |

The default model uses torchvision ImageNet V1 weights when pretrained loading is enabled, replaces the classification head, and fine-tunes on the project dataset. Input is RGB, resized to 224×224 by default, converted to a tensor and normalized using ImageNet mean/std. Training augmentation and the staged freeze/unfreeze schedule are defined in source. The saved training history contains eight epochs; the best checkpoint metadata identifies epoch 8. No external validation cohort, patient-level split, confidence calibration, threshold-selection procedure, subgroup fairness analysis or prospective result was found.

### Recorded primary evaluation artifact

The following values are read from `outputs/metrics/evaluation_metrics.json`; they are project-produced measurements over the saved test partition, not independently reproduced results.

| Metric | Recorded value |
|---|---:|
| Test samples | 1,052 |
| Accuracy | 97.34% |
| Macro precision | 97.36% |
| Macro recall/sensitivity | 97.35% |
| Macro specificity | 99.11% |
| Macro F1 | 97.35% |
| Macro one-vs-rest ROC-AUC | 0.9969 |
| Tumor-class false negatives | 22 |
| Mean inference time | 19.36 ms/image |

| Class | N | Recall | F1 | ROC-AUC | False negatives |
|---|---:|---:|---:|---:|---:|
| Glioma | 268 | 96.64% | 96.64% | 0.9961 | 9 |
| Meningioma | 267 | 96.25% | 96.62% | 0.9974 | 10 |
| Pituitary | 265 | 98.87% | 98.13% | 0.9992 | 3 |
| No Tumor | 252 | 97.62% | 98.01% | 0.9947 | 6 |

The `total_false_negatives_tumor_classes` field sums the false-negative counts for the three tumor labels; the No Tumor false negatives are shown separately in the per-class row. The metric files represent the project’s evaluation outputs and do not by themselves prove the test partition is patient-independent.

### TTA artifact and evidence grading

`evaluation_metrics_tta.json` records a horizontal-flip TTA run on the same 1,052 samples: 97.15% accuracy, 97.16% macro F1 and 24 tumor-class false negatives. The primary file is the non-TTA result and is presented as primary. Existing `README.md` and `PROJECT_REPORT.md` claims are documentation; where they agree with artifacts, they are corroborated by local files. No experiment was rerun.

## 10. Dataset and Data Processing Analysis

The raw folder is structured as `Training/` and `Testing/` with four class folders. The local dataset report identifies the public Brain Tumor MRI Dataset by Masoud Nickparvar and reports 7,200 discovered files, zero unreadable images, 187 exact duplicates removed, 1,039 additional near-duplicate occurrences, seven images removed for conflicting perceptual-hash labels, and 7,006 retained images. The split CSV itself has 7,006 rows and 14 columns.

| Partition | Glioma | Meningioma | No Tumor | Pituitary | Total |
|---|---:|---:|---:|---:|---:|
| Train | 1,250 | 1,244 | 1,177 | 1,233 | 4,904 |
| Validation | 267 | 267 | 252 | 264 | 1,050 |
| Test | 268 | 267 | 252 | 265 | 1,052 |
| Total | 1,785 | 1,778 | 1,681 | 1,762 | 7,006 |

The saved report says zero group leakage and zero patient IDs found. It also notes that patient IDs are unavailable and that distinct slices from one patient may cross partitions. Dataset origin, composition and licensing are recorded in project configuration/docs; those upstream claims were not independently verified against Kaggle in this source review. The JSON report embeds an outdated absolute root (`D:\NeuroScan-AI`) while the current workspace is `D:\project\NeuroScan-AI`; this does not change the relative paths stored in the manifest, but consumers should avoid trusting that absolute metadata.

## 11. Application Workflow and Data Flow

1. A maintainer places the source corpus under `data/raw` or runs the optional downloader.
2. The inspection script validates files, computes hashes, writes the split manifest/report and creates sample/class-distribution charts.
3. Training reads the manifest lazily, applies augmentation, optimizes the chosen architecture and writes checkpoint/history artifacts.
4. Evaluation loads a checkpoint and uses the test partition to export metrics and plots.
5. The user starts Streamlit. Pages load cached artifacts and show readiness states.
6. A user uploads an image or chooses an available held-out example. The predictor validates, normalizes and classifies it on CPU.
7. On the explainability page, Grad-CAM computes a class-specific activation map and overlay.

Files are the pipeline integration boundary. The UI consumes artifacts if present and reports when training/evaluation outputs are absent; it does not fabricate metric values in those states.

## 12. Security Architecture and Analysis

### Implemented protections

- Image extension checks and Pillow decode/error handling for uploaded/local image bytes.
- `torch.inference_mode()` for ordinary prediction.
- Checkpoint loading uses `weights_only=True` in predictor, training resume and evaluator, reducing exposure to arbitrary pickle object loading.
- Project-local cache/temp paths and no hard-coded API credentials were identified in the inspected source/configuration.
- The UI includes an educational/research medical disclaimer.

### Gaps and risks

- No authentication, authorization, user isolation, rate limiting or audit trail is implemented. This is suitable only for a trusted local demo; exposing Streamlit to a network broadens risk.
- No explicit upload byte-size, pixel-dimension or processing-time limit was found. Pillow’s safety behavior is not a substitute for application-level resource quotas.
- User-provided filenames and MRI content are sensitive data. The application’s local processing model avoids an implemented remote inference API, but local temporary/session memory and host logs still require operational protection. No retention/deletion policy is implemented.
- `st.markdown(..., unsafe_allow_html=True)` is used for the static app header/theme. It is not a user-provided HTML feature in the inspected code; future dynamic interpolation must be escaped.
- `download_dataset.py` accesses a remote archive URL. TLS/host validation and archive extraction behavior should be reviewed before use; do not run it against untrusted sources.
- Dependencies are not hash-pinned and no SBOM, vulnerability scan, dependency update policy or reproducible lockfile is present.
- Checkpoints and generated artifacts are ignored by Git in parts of the tree, so provenance and integrity may be difficult to establish. Add checksums/signatures if artifacts are distributed.
- The app is not designed or validated for clinical environments, protected health information workflows, or medical-device regulatory requirements.

No credentials were included in this report. No database or network-facing application API was found.

## 13. Database and Storage

No relational or document database is implemented. Persistence is filesystem-based: raw images, processed CSV manifests, JSON reports/metrics/history, PNG charts, local log files and PyTorch checkpoint binaries. This keeps the prototype simple but provides no transactional writes, access control, retention policy, concurrent-user isolation or built-in lineage registry. CSV manifests store absolute and relative paths plus labels, dimensions, hashes, patient/group fields and split; absolute paths reduce portability, and the dataset report’s root path is already stale.

## 14. User Interface and Features

| Page | Observed responsibility |
|---|---|
| Overview | Project purpose, readiness and available summary artifacts |
| MRI Analysis | Upload/select image, show metadata, run prediction and display four-class probabilities |
| Explainable AI | Show source image, Grad-CAM heatmap/overlay and heuristic region summary |
| Performance | Display saved metrics, confusion matrix, ROC, per-class and training curves |
| Dataset Explorer | Show split/class information, samples, preprocessing and known limitations |
| About | Architecture, technical overview and disclaimer |

The app is browser-based and appears intended for a local Streamlit server. It has no separate frontend build or REST backend. Artifact availability is reflected by status badges and informational messages.

## 15. Testing and Evaluation

Five test modules are present: `test_dashboard.py`, `test_dataset.py`, `test_gradcam.py`, `test_model.py`, and `test_prediction.py`. They cover UI smoke behavior and core data/model/inference/explanation code by their inspected contents. The repository includes `full_project_review.txt`, a captured pytest session reporting six tests collected but four collection errors. Each shown error is `ModuleNotFoundError: No module named 'config'` while importing dataset, Grad-CAM, model and prediction test modules. The captured log is historical evidence; this report did not run pytest. No coverage report or successful full-suite result was found.

Quality evidence includes saved test-set metrics and generated plots. Missing evidence includes automated test success in the supplied session log, coverage, performance under concurrent load, robustness across MRI scanners/sites, calibration, and clinical validation. The test log also indicates only six items were collected at that time despite five test modules; counts can vary by test functions and environment.

## 16. Performance Analysis

The recorded evaluation JSON reports 20.365 seconds for 1,052 images and 19.36 ms average inference per image, using a 224-pixel MobileNetV3-Small checkpoint. The code targets CPU, uses batch size 8 by default for training and zero worker processes, and captures process RSS/system RAM during training. The history artifact reports epoch times from roughly 111 to 244 seconds and system RAM usage percentages near 89% on the recorded host. These values are from one environment and are not a benchmark guarantee. No GPU benchmark, concurrency test, memory stress test, latency distribution, or cold-start measurement was found. Grad-CAM requires backward propagation and will cost more than ordinary inference.

## 17. Technical Strengths

- Clear component boundaries and reusable model/prediction/metric functions.
- Reproducible seeds and central configuration for paths, classes and hyperparameters.
- Disk-backed data access and CPU-aware loader defaults.
- Exact duplicate removal and group-aware split logic, with explicit leakage reporting.
- Per-class metrics, confusion matrix, ROC-AUC and false-negative reporting rather than accuracy alone.
- Checkpoint resume and best-model selection.
- Real artifact-aware UI behavior and no hardcoded fallback evaluation scores.
- Grad-CAM implementation with hook cleanup and model synchronization.
- Disclaimer and documented limits around slice-level data and interpretability.

## 18. Limitations and Identified Issues

1. **Not clinically validated.** The model handles 2D slices and lacks patient history, volume context and external-cohort validation.
2. **Patient leakage remains possible.** dHash grouping is not patient identity; no patient IDs were found.
3. **Dataset provenance/shift.** The data is heterogeneous and public; source composition and license claims need upstream verification.
4. **Test collection failure recorded.** Four modules failed to import `config` in the supplied pytest log. Fix test path/package configuration and establish a clean run before relying on regression protection.
5. **Mutable dependencies.** Requirements specify lower bounds only, making environments drift over time.
6. **Portability metadata.** Dataset report contains an obsolete absolute root; manifest absolute paths may also bind to one machine.
7. **Security posture is prototype-level.** No auth, quotas, retention controls or production deployment configuration.
8. **XAI limits.** Grad-CAM is coarse and can highlight spurious correlations; the text summary is heuristic.
9. **Evaluation reproducibility.** Results exist, but the exact environment, artifact hashes and immutable dataset version are not captured together.
10. **No confidence calibration.** Softmax outputs are displayed as probabilities without evidence of calibration.

## 19. Recommendations and Future Improvements

| Priority | Recommendation | Reason |
|---|---|---|
| P0 | Keep the product labeled research-only; prohibit clinical decision use and add clear prediction uncertainty/limitations in the UI | Avoid overstating a single-dataset classifier |
| P1 | Repair test import configuration and record a successful CI run with coverage | Current captured test session has collection failures |
| P1 | Create a patient-level split from verified patient IDs and evaluate externally | dHash cannot guarantee patient independence or generalization |
| P1 | Add upload size/pixel limits, controlled error messages, retention controls and deployment access restrictions | Reduce resource-exhaustion and privacy exposure |
| P1 | Pin and hash dependencies; record Python/platform/torch versions and checkpoint/data checksums | Improve reproducibility and supply-chain confidence |
| P2 | Store portable relative paths and regenerate dataset metadata from the active root | Eliminate stale machine-specific roots |
| P2 | Add calibration analysis, confidence intervals, subgroup/site analysis and threshold-specific sensitivity reporting | Better characterize error and uncertainty |
| P2 | Add patient/volume-aware workflows and DICOM handling only with domain review | Current system is slice-level and format-limited |
| P2 | Version data, model, preprocessing and metric artifacts together; preserve experiment manifests | Establish traceability |
| P3 | Benchmark cold start, single-image and concurrent requests on target hardware; profile Grad-CAM separately | Quantify actual deployment performance |

## 20. Installation and Execution Guide

The following commands are derived from the repository README and scripts; they were not executed for this report. Use a trusted, licensed dataset and review the dependency index before installation.

```powershell
cd D:\project\NeuroScan-AI
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Place the dataset under data\raw, or run the optional downloader.
python training\inspect_dataset.py
python training\train.py
python training\evaluate.py
streamlit run app.py
```

Optional controls include `python training\train.py --epochs 10 --batch-size 8 --img-size 224`, `--resume`, and evaluator `--tta`. Training/evaluation can be computationally expensive. The dashboard can still launch without trained artifacts, but prediction and result views depend on those artifacts.

## 21. Conclusion

NeuroScan AI is a coherent educational prototype with implemented data preparation, transfer learning, evaluation, explainability and interactive visualization. Its local artifacts document a strong result on the project’s held-out slice partition, but those results do not establish clinical safety or patient-level generalization. The most immediate engineering work is to repair and demonstrate the test suite, make dataset/model provenance portable and reproducible, and constrain the app before any shared deployment. The project should remain explicitly research-only.

## 22. Glossary

| Term | Meaning |
|---|---|
| CNN | Convolutional neural network for spatial image feature extraction |
| Transfer learning | Reusing pretrained network features and adapting a task-specific output head |
| Epoch | One pass through the training partition |
| dHash | Difference perceptual hash used to group visually similar images |
| SHA-256 | Cryptographic digest used here to identify byte-identical files |
| StratifiedGroupKFold | Split method that balances labels while keeping groups together |
| Softmax | Function mapping class logits to nonnegative values summing to one |
| Grad-CAM | Gradient-weighted class activation map for coarse model visualization |
| ROC-AUC | Area under receiver operating characteristic curve; ranking metric |
| Sensitivity/recall | Share of examples of a class correctly detected |
| Specificity | Share of non-class examples correctly rejected in one-vs-rest framing |
| TTA | Test-time augmentation; combine predictions over transformed inputs |
| Checkpoint | Saved model and optionally optimizer/training state |
| RSS | Resident set size, an estimate of memory held by a process |

## 23. References and Technical Sources

### Local project sources inspected

- `README.md`, `config.py`, `requirements.txt`, `.gitignore`, `.streamlit/config.toml`
- `app.py`, all modules under `dashboard/`, `models/`, `inference/`, `explainability/`, `training/`, and `utils/`
- `tests/test_dashboard.py`, `tests/test_dataset.py`, `tests/test_gradcam.py`, `tests/test_model.py`, `tests/test_prediction.py`
- `data/processed/splits.csv`, `data/processed/duplicates_report.csv`
- `outputs/reports/dataset_report.json`, training history JSON/CSV, evaluation metrics JSON (standard and TTA), per-class and confusion-matrix CSVs, ROC JSON, generated PNG charts, and `outputs/logs/neuroscan.log`
- `PROJECT_REPORT.md` and `full_project_review.txt` (treated as project documentation/log evidence, not as independent validation)

### Upstream technical references cited by project configuration

- [Brain Tumor MRI Dataset, Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) — dataset identity/source as recorded by the repository. Verify current license and provenance directly before redistribution.
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html) — framework reference.
- [Torchvision model documentation](https://pytorch.org/vision/stable/models.html) — model/weights API reference.
- [Streamlit documentation](https://docs.streamlit.io/) — application framework reference.
- [scikit-learn StratifiedGroupKFold documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) — group-aware splitting API reference.
- Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,” ICCV 2017 — method reference; the repository implements the standard gradient-weighted activation-map approach.

---

**Evidence note:** Quantitative results and dataset counts in this report are extracted from local project artifacts. They are reported measurements, not independently rerun experiments. Security findings describe inspected implementation and should be revisited if deployment or code changes.
