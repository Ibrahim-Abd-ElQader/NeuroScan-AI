# 🧠 NeuroScan AI

### Explainable Deep Learning for Brain MRI Classification

\<p align="center">
&#x20; \<strong>Turning Brain MRI Images into Explainable AI Predictions.\</strong>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Computer%20Vision-Medical%20AI-0A9396](https://img.shields.io/badge/Computer%20Vision-Medical%20AI-0A9396)" />
&#x20; \<img src="[https://img.shields.io/badge/Explainable%20AI-Grad--CAM-6A5ACD](https://img.shields.io/badge/Explainable%20AI-Grad--CAM-6A5ACD)" />
&#x20; \<img src="[https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white](https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Hardware-CPU%20Optimized-success](https://img.shields.io/badge/Hardware-CPU%20Optimized-success)" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Research%20Prototype-orange](https://img.shields.io/badge/Status-Research%20Prototype-orange)" />
\</p>

---

## 🚀 Overview

**NeuroScan AI** is an end-to-end Explainable Artificial Intelligence platform designed to classify brain MRI images into four categories using Deep Learning and Computer Vision.

Built with **PyTorch**, **MobileNetV3-Small**, and **Grad-CAM**, the platform combines an optimized image-classification pipeline with visual explainability and a comprehensive interactive dashboard.

Rather than focusing exclusively on prediction accuracy, NeuroScan AI emphasizes the engineering practices behind a reliable machine learning workflow:

- Structured dataset inspection and preprocessing.
- Duplicate-aware dataset splitting.
- Transfer learning and model fine-tuning.
- Quantitative model evaluation.
- CPU-efficient inference.
- Visual model explainability.
- Interactive result exploration.

The application is designed to operate on standard Windows laptops, including systems without a dedicated NVIDIA GPU.

> **Project Philosophy:** Building useful AI systems means going beyond predictions. Models should also be measurable, interpretable, reproducible, and developed with a clear understanding of their limitations.

---

## 🎯 Problem Statement

Brain MRI analysis involves interpreting complex medical images, where identifying different tumor categories is an important research challenge.

This project explores how modern Deep Learning techniques can be applied to MRI image classification while making model behavior more transparent through Explainable AI.

NeuroScan AI addresses this problem by developing a complete image-classification workflow that combines a lightweight convolutional neural network, structured data processing, performance evaluation, and visual explanations.

### Classification Categories

| Class          | Description                                                 |
| -------------- | ----------------------------------------------------------- |
| **Glioma**     | Glioma tumor category                                       |
| **Meningioma** | Meningioma tumor category                                   |
| **Pituitary**  | Pituitary tumor category                                    |
| **No Tumor**   | No tumor detected in the input image according to the model |

---

## ✨ Key Features

### 1. Deep Learning & Computer Vision

- MobileNetV3-Small pretrained on ImageNet.
- Transfer Learning with staged backbone freezing and fine-tuning.
- Four-class classification architecture.
- Optional ResNet18 baseline implementation.
- PyTorch-based training and inference.

### 2. Explainable Artificial Intelligence

- Custom Grad-CAM implementation.
- Forward and backward activation hooks.
- Class-specific activation heatmaps.
- Heatmap overlays on original MRI images.
- Peak activation region visualization.
- Human-readable explanatory summaries.

### 3. Advanced Dataset Processing

- Image integrity validation.
- Corrupted image detection.
- SHA-256 exact duplicate detection.
- Perceptual hashing using 64-bit dHash.
- Near-duplicate grouping.
- Reproducible group-stratified dataset splitting.
- Class distribution and dataset quality reports.

### 4. CPU & Memory Optimization

- CPU-only PyTorch execution.
- Designed for Windows laptops with 8 GB RAM.
- Lazy disk-backed dataset loading.
- Configurable batch sizes.
- Memory and epoch-duration monitoring.
- Early stopping.
- Checkpoint saving and training resumption.

### 5. Comprehensive Model Evaluation

- Accuracy.
- Precision.
- Recall / Sensitivity.
- Specificity.
- Macro and Weighted F1-score.
- One-vs-Rest ROC-AUC.
- Confusion Matrix.
- False Negative analysis.
- Exportable evaluation reports and charts.

### 6. Interactive Dashboard

A six-page Streamlit application that brings the entire project workflow into one interface.

---

## 📊 Recorded Model Performance

The primary MobileNetV3-Small evaluation artifact reports the following results on the held-out test partition:

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Test%20Accuracy-97.34%25-success?style=for-the-badge](https://img.shields.io/badge/Test%20Accuracy-97.34%25-success?style=for-the-badge)" />
&#x20; \<img src="[https://img.shields.io/badge/Macro%20F1-97.35%25-blue?style=for-the-badge](https://img.shields.io/badge/Macro%20F1-97.35%25-blue?style=for-the-badge)" />
&#x20; \<img src="[https://img.shields.io/badge/ROC--AUC-0.9969-purple?style=for-the-badge](https://img.shields.io/badge/ROC--AUC-0.9969-purple?style=for-the-badge)" />
\</p>

| Evaluation Metric           |    Recorded Result |
| --------------------------- | -----------------: |
| Test Samples                |              1,052 |
| Accuracy                    |         **97.34%** |
| Macro F1-Score              |         **97.35%** |
| Macro ROC-AUC               |         **0.9969** |
| Tumor-Class False Negatives |             **22** |
| Average CPU Inference Time  | **19.36 ms/image** |

### Understanding the Results

The project evaluates model performance using multiple metrics rather than relying exclusively on accuracy.

- **Accuracy:** Measures the proportion of correctly classified samples.
- **Precision:** Measures how many positive predictions are correct.
- **Recall / Sensitivity:** Measures the proportion of actual positive samples detected.
- **Specificity:** Measures the proportion of actual negative samples correctly identified.
- **Macro F1-Score:** Evaluates the balance between precision and recall across all four classes.
- **ROC-AUC:** Measures the model's ability to distinguish between classes using a One-vs-Rest approach.

**Important:** These figures represent recorded project evaluation results. They are not independently reproduced benchmarks, guarantees of future performance, or evidence of clinical effectiveness.

---

## 🏗️ System Architecture

NeuroScan AI follows a modular architecture that separates dataset processing, model training, inference, explainability, evaluation, and application presentation.

### High-Level Workflow

```mermaid
flowchart TD
    A["Raw Brain MRI Dataset"] --> B["Dataset Inspection"]
    B --> C["Image Validation"]
    C --> D["Duplicate Detection"]
    D --> E["Group-Stratified Splitting"]
    E --> F["Training / Validation / Test"]

    F --> G["PyTorch Dataset & Transforms"]
    G --> H["MobileNetV3-Small"]
    H --> I["Model Training"]
    I --> J["Saved Checkpoints"]

    J --> K["Model Evaluation"]
    J --> L["MRI Inference"]

    K --> M["Metrics & Evaluation Reports"]
    L --> N["Class Probabilities"]
    L --> O["Grad-CAM"]
    O --> P["Heatmaps & Overlays"]

    M --> Q["Streamlit Dashboard"]
    N --> Q
    P --> Q
```

### Main Components

| Component         | Responsibility                                             |
| ----------------- | ---------------------------------------------------------- |
| `training/`       | Dataset inspection, preprocessing, training and evaluation |
| `models/`         | CNN architectures and model checkpoints                    |
| `inference/`      | Reusable MRI prediction engine                             |
| `explainability/` | Grad-CAM implementation                                    |
| `dashboard/`      | Interactive multipage application                          |
| `utils/`          | Metrics, logging, reproducibility and visualization        |
| `tests/`          | Automated testing modules                                  |
| `outputs/`        | Evaluation results, reports and generated charts           |

---

## 🧠 Deep Learning Architecture

### MobileNetV3-Small

The primary classification model is **MobileNetV3-Small**, a lightweight convolutional neural network pretrained on ImageNet.

It was selected to balance computational efficiency and classification performance, especially on CPU-oriented hardware.

### Transfer Learning Strategy

The training pipeline uses a staged fine-tuning approach:

1. Load pretrained ImageNet weights.
2. Adapt the classification head to four output classes.
3. Freeze the backbone during the initial head-training stage.
4. Unfreeze and fine-tune the network.
5. Optimize using AdamW.
6. Apply balanced Cross-Entropy Loss.
7. Adjust the learning rate using ReduceLROnPlateau.
8. Apply early stopping and save model checkpoints.

### Training Features

- Configurable image resolution.
- Configurable batch size and number of epochs.
- Deterministic seed configuration.
- CPU-aware data loading.
- Training history tracking.
- Best-model checkpoint selection.
- Last-checkpoint resumption.

---

## 🔍 Explainable AI — Grad-CAM

One of the most important components of NeuroScan AI is its Explainable AI implementation.

A classification model can produce a prediction without clearly communicating which visual features influenced its decision.

**Grad-CAM (Gradient-weighted Class Activation Mapping)** provides a visual explanation by using gradients flowing into the final convolutional feature maps to generate class-specific activation maps.

### How It Works

1. Perform a forward pass through the CNN.
2. Capture feature-map activations.
3. Calculate gradients for the selected target class.
4. Compute channel importance weights.
5. Generate and normalize the activation heatmap.
6. Resize and overlay the heatmap onto the original MRI image.

### Grad-CAM Outputs

- Original MRI image.
- Activation heatmap.
- Heatmap overlay.
- Peak activation region.
- Prediction-related explanatory summary.

This allows users to inspect which broad image regions were influential in a particular prediction.

> Grad-CAM is a visualization technique, not a medical segmentation algorithm. Its heatmaps do not establish tumor boundaries or prove that the model is relying on clinically meaningful features.

---

## 🖥️ Interactive Application

NeuroScan AI includes a six-page Streamlit dashboard.

| Page                       | Functionality                                               |
| -------------------------- | ----------------------------------------------------------- |
| **01 — Overview**          | Project introduction, model status and key indicators       |
| **02 — MRI Analysis**      | Upload MRI images and obtain classification predictions     |
| **03 — Explainable AI**    | Explore Grad-CAM heatmaps and visual explanations           |
| **04 — Model Performance** | Inspect evaluation metrics, confusion matrices and charts   |
| **05 — Dataset Explorer**  | Explore dataset statistics, splits and image samples        |
| **06 — About**             | Technical architecture, project information and limitations |

The dashboard connects the model pipeline and its saved evaluation artifacts through a unified interface.

---

## 🗂️ Dataset & Data Engineering

**Dataset:** [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

The dataset contains MRI images representing four classification categories.

### Dataset Processing Pipeline

The inspection pipeline performs:

- Image file discovery.
- Image decoding and integrity checks.
- SHA-256 hashing for exact duplicate detection.
- 64-bit difference hashing for perceptual similarity grouping.
- Duplicate and near-duplicate reporting.
- Group-aware stratified dataset splitting.

### Dataset Splitting

| Partition  | Percentage |
| ---------- | ---------: |
| Training   |        70% |
| Validation |        15% |
| Testing    |        15% |

The splitting process aims to prevent exact and detected near-duplicate images from appearing across different partitions.

However, perceptual similarity grouping does not guarantee patient-level independence because verified patient identifiers are unavailable in the public dataset.

---

## 📁 Project Structure

```text
NeuroScan-AI/
│
├── app.py
├── config.py
├── requirements.txt
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── architecture.py
│   └── checkpoints/
│
├── training/
│   ├── download_dataset.py
│   ├── inspect_dataset.py
│   ├── transforms.py
│   ├── dataset.py
│   ├── train.py
│   └── evaluate.py
│
├── inference/
│   └── predictor.py
│
├── explainability/
│   └── gradcam.py
│
├── dashboard/
│   ├── components/
│   └── pages/
│
├── utils/
│   ├── logging_config.py
│   ├── metrics.py
│   ├── reproducibility.py
│   └── visualization.py
│
├── tests/
│
├── data/
│   ├── raw/
│   └── processed/
│
└── outputs/
    ├── metrics/
    ├── graphs/
    └── reports/
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Windows 10/11.
- Python 3.10 or later.
- Git.
- Recommended: 8 GB RAM or more.
- NVIDIA GPU is not required.

### 1. Clone the Repository

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd NeuroScan-AI
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Place the Kaggle Brain Tumor MRI Dataset under:

```text
data/
└── raw/
```

The supported dataset structures include:

```text
data/raw/
├── Training/
└── Testing/
```

Or four class folders:

```text
data/raw/
├── glioma/
├── meningioma/
├── pituitary/
└── notumor/
```

Alternatively, use the optional dataset downloader:

```powershell
python training/download_dataset.py
```

### 5. Inspect the Dataset

Run the dataset inspection and splitting pipeline:

```powershell
python training/inspect_dataset.py
```

This generates the processed dataset manifest and inspection reports.

### 6. Train the Model

Start CPU-based training:

```powershell
python training/train.py
```

Custom training configuration:

```powershell
python training/train.py --epochs 10 --batch-size 8 --img-size 224
```

Resume training from a saved checkpoint:

```powershell
python training/train.py --resume
```

### 7. Evaluate the Model

Run evaluation on the isolated test partition:

```powershell
python training/evaluate.py
```

Evaluation artifacts are exported to the `outputs/` directory.

### 8. Run Automated Tests

```powershell
pytest -v
```

### 9. Launch NeuroScan AI

Start the Streamlit dashboard:

```powershell
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

---

## 📈 Outputs & Artifacts

The project organizes generated artifacts into dedicated directories.

| Directory             | Contents                                           |
| --------------------- | -------------------------------------------------- |
| `outputs/metrics/`    | Evaluation metrics, CSV files and training history |
| `outputs/graphs/`     | Confusion matrices, ROC charts and visual reports  |
| `outputs/reports/`    | Dataset inspection and statistical reports         |
| `models/checkpoints/` | Saved model checkpoints                            |
| `data/processed/`     | Dataset split manifests and duplicate reports      |

These artifacts make it possible to inspect the training process and model evaluation independently of the dashboard.

---

## ⚠️ Limitations & Responsible AI

NeuroScan AI is an educational and research prototype. It has not been clinically validated.

Known limitations include:

**1. Patient-Level Independence**

The public dataset does not provide verified patient identifiers across all images. Although duplicate-aware splitting reduces exact and near-duplicate leakage, different slices from the same patient may still appear in separate partitions.

**2. 2D Image Classification**

The model processes individual 2D MRI images rather than complete 3D MRI volumes. It does not incorporate patient history or other clinical information.

**3. Dataset Heterogeneity**

The dataset combines public MRI sources with different resolutions and image characteristics, which may affect generalization.

**4. Explainability Limitations**

Grad-CAM provides coarse visual attribution rather than precise tumor segmentation or clinically verified explanations.

**5. External Validation**

Performance on independent hospitals, scanners, populations and external datasets has not been established.

**6. Deployment Readiness**

The application is intended for trusted local research and demonstration. Production deployment would require additional authentication, access controls, resource limits, privacy safeguards and security hardening.

### Medical Disclaimer

**NeuroScan AI is strictly intended for educational and research purposes. It must not be used for medical diagnosis, treatment decisions, or patient care. Predictions require no interpretation as clinical conclusions. Always rely on qualified medical professionals for healthcare decisions.**

---

## 🔮 Future Development

Potential directions for future improvements include:

- Patient-level dataset partitioning using verified patient identifiers.
- External dataset validation and cross-domain evaluation.
- Confidence calibration and uncertainty estimation.
- 3D MRI analysis and volumetric deep learning.
- DICOM imaging support.
- Improved explainability and localization techniques.
- Automated CI/CD and expanded regression testing.
- Model and dataset version tracking.
- Production-grade deployment and security controls.

These are proposed development directions, not claims about existing functionality.

---

## 🛠️ Technology Stack

| Category                 | Technologies                   |
| ------------------------ | ------------------------------ |
| Programming Language     | Python                         |
| Deep Learning            | PyTorch, Torchvision           |
| Model Architecture       | MobileNetV3-Small, ResNet18    |
| Computer Vision          | Pillow, NumPy                  |
| Explainable AI           | Grad-CAM                       |
| Machine Learning Metrics | Scikit-learn                   |
| Data Processing          | Pandas                         |
| Visualization            | Plotly, Matplotlib             |
| Web Application          | Streamlit                      |
| Testing                  | Pytest                         |
| Dataset                  | Kaggle Brain Tumor MRI Dataset |

---

## 👨‍💻 Project Information

**Project:** NeuroScan AI

**Category:** Artificial Intelligence / Deep Learning / Computer Vision / Explainable AI

**Primary Architecture:** MobileNetV3-Small

**Application Framework:** Streamlit

**Research Focus:** Explainable Brain MRI Image Classification

**Development Environment:** Python / PyTorch / Windows

---

## ⭐ Final Note

NeuroScan AI represents an exploration of how Deep Learning, Computer Vision, and Explainable AI can be combined into a complete, interactive medical-imaging research platform.

From dataset engineering and transfer learning to model evaluation and visual explainability, the project demonstrates the importance of approaching AI development as a complete engineering discipline.

**The goal is not simply to build a model that predicts — but to build a system whose workflow, performance, and limitations can be understood and evaluated.**

---

\<p align="center">   \<strong>NeuroScan AI — Making Deep Learning More Explainable.\</strong> \</p>

\<p align="center">   Built with Python, PyTorch, and a passion for Artificial Intelligence. \</p>
