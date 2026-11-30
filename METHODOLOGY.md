# Project Methodology - Custom Object Detection System

This document details the engineering choices, dataset analysis, model architecture decisions, and evaluation results for the blood cell count and detection system.

---

## 1. Dataset Selection

We selected the **Blood Cell Count and Detection (BCCD)** dataset, sourced from Roboflow Universe.
- **Image Count**: 874 images.
- **Classes (3)**: `Platelets`, `RBC` (Red Blood Cells), and `WBC` (White Blood Cells).
- **Format**: Originally exported in COCO JSON format, then parsed, split, and augmented.

### Why BCCD?
1. **Compliance**: It contains 874 images, satisfying the requirement of a public dataset with at least 500 images.
2. **Class Distribution**: It has 3 distinct classes, falling perfectly within the requested 2-5 class range.
3. **Domain Relevance**: Bounding box regression and classification are critical in medical imaging where automated cell counting can assist hematologists in diagnosing diseases (e.g., anemia, leukemia).

---

## 2. Model Architecture Selection: YOLOv8 Nano

We chose **YOLOv8 Nano (yolov8n)** as our core object detection model.

| Metric / Feature | YOLOv8 Nano (yolov8n) | Faster R-CNN (ResNet50) |
|---|---|---|
| **Parameters** | ~3.2M | ~41.5M |
| **FLOPs** | 8.1 GFLOPs | ~135 GFLOPs |
| **Inference Latency (CPU)** | ~65 ms | >400 ms |
| **Training Speed (CPU)** | Fast (~15 mins/epoch) | Extremely Slow (>2 hours/epoch) |
| **Detection Scheme** | Single-stage (Anchor-free) | Two-stage (Anchor-based) |

### Rationale
1. **Compute Constraint**: Since CUDA is unavailable in this environment, training must be executed entirely on the CPU. A two-stage detector like Faster R-CNN requires too many floating-point operations (FLOPs), leading to extremely long training times. YOLOv8 Nano is optimized for edge devices and lightweight CPU training.
2. **Speed & Latency**: Real-time applications require low-latency inference. YOLOv8 Nano achieves ~65ms CPU latency per image, making it highly responsive in our FastAPI REST endpoint.
3. **Anchor-Free Design**: YOLOv8 uses an anchor-free box regression scheme, directly predicting the cell center and offsets. This simplifies hyperparameter selection and improves bounding box regression performance on dense classes (like RBC).

---

## 3. Data Augmentation Strategy

Data augmentation for object detection requires synchronous coordinate transformations. We implemented a bounding-box-aware augmentation pipeline using `albumentations`:

1. **HorizontalFlip (Spatial)**: Flips the image and coordinates horizontally with a probability of 0.5. This prevents the model from learning spatial bias.
2. **ShiftScaleRotate (Spatial)**: Translates, scales, and rotates the image by small margins (up to 15 degrees) with a probability of 0.5. This handles rotation and scale variances in cell slide imaging.
3. **RandomBrightnessContrast (Color Space)**: Adjusts brightness and contrast with a probability of 0.5. This simulates varying laboratory illumination conditions and stain intensity differences in smear preparation.

Augmentations were strictly applied **only to the training split** (611 images) to ensure that the validation (131 images) and test (132 images) sets remained clean and representative of real-world inputs.

---

## 4. Evaluation Metrics Analysis

After training the model for 3 epochs on the CPU, we evaluated it on the unseen test split.

### Final Metrics
- **mAP@0.5**: **0.7764 (77.64%)**
- **mAP@0.5:0.95**: **0.4436 (44.36%)**

### Class-by-Class Analysis

| Class | Precision (P) | Recall (R) | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| **WBC** | 0.741 | 0.917 | **0.923** | **0.584** |
| **RBC** | 0.781 | 0.522 | **0.729** | **0.453** |
| **Platelets** | 0.687 | 0.713 | **0.678** | **0.293** |

#### Why WBC Performed Well (mAP@0.5 = 92.3%)
White Blood Cells are physically much larger than Red Blood Cells and Platelets, and they contain stained nuclei (yielding high color contrast). The model easily extracts their semantic features, resulting in excellent localization and near-perfect recall (91.7%).

#### Why RBC Performed Moderately (mAP@0.5 = 72.9%)
Red Blood Cells are the most abundant instances in the dataset (1581 instances). Due to their high density in blood smears, RBCs frequently overlap, cluster, or are cut off by image borders. This overlaps makes it difficult for Non-Maximum Suppression (NMS) to distinguish individual cells, dragging down recall (52.2%).

#### Why Platelets Struggled (mAP@0.5 = 67.8%)
Platelets are very small, sparse, and faint. Because of their tiny scale, spatial downsampling in the model backbone reduces their feature representation. Furthermore, dust particles or staining noise in the background can easily be confused with Platelets, leading to lower classification confidence.
