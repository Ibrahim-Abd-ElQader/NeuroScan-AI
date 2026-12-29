# 🧠 NeuroScan AI

### Explainable Deep Learning for Brain MRI Classification

<p align="center">
  <strong>Turning Brain MRI Images into Explainable AI Predictions.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Computer%20Vision-Medical%20AI-0A9396" />
  <img src="https://img.shields.io/badge/Explainable%20AI-Grad--CAM-6A5ACD" />
  <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Hardware-CPU%20Optimized-success" />
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-orange" />
</p>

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

| Class | Description |
|---|---|
| **Glioma** | Glioma tumor category |
| **Meningioma** | Meningioma tumor category |
| **Pituitary** | Pituitary tumor category |
| **No Tumor** | No tumor detected in the input image according to the model |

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

<p align="center">
  <img src="https://img.shields.io/badge/Test%20Accuracy-97.34%25-success?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Macro%20F1-97.35%25-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/ROC--AUC-0.9969-purple?style=for-the-badge" />
</p>

| Evaluation Metric | Recorded Result |
|---|---:|
| Test Samples | 1,052 |
| Accuracy | **97.34%** |
| Macro F1-Score | **97.35%** |
| Macro ROC-AUC | **0.9969** |
| Tumor-Class False Negatives | **22** |
| Average CPU Inference Time | **19.36 ms/image** |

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
    B -->
