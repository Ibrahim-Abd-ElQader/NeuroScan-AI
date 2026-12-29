# تقرير مشروع NeuroScan AI

> **إخلاء مسؤولية طبي:** هذا المشروع مخصص للأغراض التعليمية والبحثية فقط، وليس بديلاً عن التشخيص الطبي المتخصص أو التقييم السريري.

---

## 1. نظرة عامة
**NeuroScan AI** هو منصة تعليمية وبحثية للتصوير الطبي بالذكاء الاصطناعي، مصممة لتصنيف صور أشعة الرنين المغناطيسي للدماغ (2D Brain MRI) إلى أربع فئات:
- **Glioma**
- **Meningioma**
- **Pituitary**
- **No Tumor**

تم بناء المشروع ليعمل بكفاءة على **المعالج (CPU فقط)** وأجهزة بذاكرة **8 GB RAM** على نظام Windows، مع واجهة ويب تفاعلية من 6 صفحات مبنية بـ **Streamlit**.

---

## 2. البنية والمكونات الأساسية
- **الإعدادات ونقطة الدخول:**
  - `config.py`: إدارة المسارات مركزيًا داخل `D:\project\NeuroScan-AI` (بما فيها `.cache` و`.tmp` و`data` و`models` و`outputs`).
  - `app.py`: نقطة دخول تطبيق **Streamlit** وتضم 6 صفحات:
    1. `Overview` (`dashboard/pages/overview.py`)
    2. `MRI Analysis` (`dashboard/pages/mri_analysis.py`)
    3. `Explainable AI` (`dashboard/pages/explainable_ai.py`)
    4. `Performance` (`dashboard/pages/model_performance.py`)
    5. `Dataset` (`dashboard/pages/dataset_explorer.py`)
    6. `About` (`dashboard/pages/about.py`)
- **النموذج والذكاء الاصطناعي القابل للتفسير:**
  - `models/architecture.py`: يدعم معمارية **MobileNetV3-Small** (الأساسية) و**ResNet18** (خيار إضافي) عبر Transfer Learning.
  - `explainability/gradcam.py`: توليد خرائط **Grad-CAM** الحرارية من الطبقة الالتفافية الأخيرة (`Conv2dNormActivation`) لتوضيح المناطق التي ركّز عليها النموذج.
  - `inference/predictor.py`: محرك استدلال لصورة واحدة باستخدام `torch.inference_mode`.
- **مسار البيانات والتدريب والتقييم:**
  - `training/download_dataset.py` و`training/inspect_dataset.py`: تنزيل وفحص البيانات وإزالة التكرارات وتقسيمها.
  - `training/train.py` و`training/evaluate.py`: حلقة التدريب على CPU مع Early Stopping وحفظ/استئناف الـ Checkpoints، والتقييم على مجموعة الاختبار المعزولة.
- **الاعتماديات (`requirements.txt`):** PyTorch CPU (`>=2.2.0`)، torchvision (`>=0.17.0`)، Streamlit (`>=1.57.0`)، scikit-learn، Plotly، Matplotlib، Pillow، Pandas، NumPy، psutil، tqdm، pytest.

---

## 3. ملخص البيانات وتقسيمها (`outputs/reports/dataset_report.json`)
- **المصدر:** Brain Tumor MRI Dataset (Kaggle - Masoud Nickparvar، يجمع بيانات من Figshare وSARTAJ وBr35H).
- **إجمالي الملفات المكتشفة:** `7,200` صورة (7,196 JPEG و4 PNG)، بدون صور تالفة (`0`).
- **تنظيف ومنع تسرب البيانات (Leakage-Safe):**
  - تم اكتشاف وإزالة `187` تكرارًا مطابقًا تمامًا (SHA-256).
  - تم إزالة `7` صور ذات تصنيفات متعارضة.
  - استخدام **Perceptual-hash (`dHash`) + `StratifiedGroupKFold`** لضمان عدم تسرب الصور المتقاربة (`leaked_groups_across_splits: 0`).
- **البيانات الصالحة النهائية (`7,006` صورة):**
  - **Glioma:** `1,785` (25.48%)
  - **Meningioma:** `1,778` (25.38%)
  - **Pituitary:** `1,762` (25.15%)
  - **No Tumor:** `1,681` (23.99%)
- **التقسيم (70% / 15% / 15%):**
  - `train`: **4,904** صورة
  - `val`: **1,050** صورة
  - `test`: **1,052** صورة

---

## 4. ملخص التدريب والأداء

### التدريب (`outputs/metrics/training_history.json`)
- استمر التدريب المحفوظ لـ **8 Epochs** بمعمارية `mobilenet_v3_small` (`1,521,956` معامل).
- تطور الأداء من Epoch 1 إلى Epoch 8:
  - `val_acc`: ارتفعت من **80.19%** إلى **96.00%**
  - `val_macro_f1`: ارتفع من **80.18%** إلى **96.04%**
  - `val_loss`: انخفض من **0.58001** إلى **0.11567**
- ملفات الأوزان المحفوظة في `models/checkpoints/`: `best_model.pt`، `last_checkpoint.pt`، `mobilenet_best_9734.pt`.

### التقييم على مجموعة الاختبار المعزولة (`outputs/metrics/evaluation_metrics.json`)
تم التقييم على **1,052** صورة اختبار بحجم `224x224` (متوسط زمن الاستدلال **19.36 ms/image**):
- **Accuracy:** **97.34%** (`0.97338`)
- **Macro Precision:** **97.36%**
- **Macro Recall / Sensitivity:** **97.35%**
- **Macro Specificity:** **99.11%**
- **Macro F1-Score:** **97.35%**
- **Macro ROC-AUC:** **0.9969**
- **إجمالي الحالات السلبية الكاذبة لأورام الدماغ (False Negatives):** `22` حالة

**الأداء لكل فئة:**

| الفئة | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Glioma** | 268 | 96.64% | 96.64% | 98.85% | 96.64% | 0.9961 |
| **Meningioma** | 267 | 96.98% | 96.25% | 98.98% | 96.62% | 0.9974 |
| **Pituitary** | 265 | 97.40% | 98.87% | 99.11% | 98.13% | 0.9992 |
| **No Tumor** | 252 | 98.40% | 97.62% | 99.50% | 98.01% | 0.9947 |

---

## 5. الاختبارات والمحدوديات الموثقة
- **الاختبارات الآلية (`tests/`):** يضم المشروع 5 ملفات اختبار: `test_dashboard.py`، `test_dataset.py`، `test_gradcam.py`، `test_model.py`، `test_prediction.py`.
- **المحدوديات الموثقة في `README.md` وتقرير البيانات:**
  - غياب معرفات المرضى الموثقة عبر جميع الشرائح في بيانات Kaggle؛ لذا يحدّ `dHash` من تسرب الشرائح المتشابهة لكنه لا يمنع تمامًا وجود شرائح مختلفة شكليًا لنفس المريض.
  - اختلاف دقة الصور وتباينها لكون البيانات مجمعة من عدة مصادر عامة.
  - الاعتماد على شرائح ثنائية الأبعاد (2D) دون سياق حجمي ثلاثي الأبعاد (3D) أو تاريخ مرضي.
  - خرائط Grad-CAM تعطي تفسيرًا مكانيًا تقريبيًا وليست تجزئة طبية دقيقة للورم (Segmentation).
