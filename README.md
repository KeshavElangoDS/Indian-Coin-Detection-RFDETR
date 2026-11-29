README.md


# RF-DETR Based Indian Coin Detection (Multi-Class)

## Project Overview

This project implements **multi-class object detection** using **RF-DETR (Small variant)** to identify Indian coin denominations from images.

### Objective

To detect and classify Indian coins into:

- ₹1  
- ₹2  
- ₹5  
- ₹10  
- ₹20  

Designed as:

- Portfolio submission  
- Offline evaluation benchmark  
- Transformer-based object detection study under compute constraints  

---

## Use Case

- Vision-based currency recognition
- Coin denomination detection
- Transformer detector benchmarking on small datasets

> Not designed for real-time fintech deployment — focus is evaluation and architecture understanding.

---

# Dataset Description

**Source:**  
https://universe.roboflow.com/amit-singh-2q3dg/coins-mio6z/1  

### Dataset Split

| Split | Images |
|-------|--------|
| Train | 162 |
| Valid | 46 |
| Test  | 24 |

### Classes (6 total)

- coins (dummy class – no images)
- 1
- 2
- 5
- 10
- 20

Annotation Format: **COCO JSON**  
Image Resolution: **640 × 640**

---

# Training Configuration (T4 Optimized)

| Parameter | Value |
|------------|--------|
| GPU | NVIDIA T4 (Colab Free) |
| Epochs | 40 (Early stopped) |
| Batch Size | 2 |
| Gradient Accumulation | 8 |
| Learning Rate | 1e-4 |
| Image Size | 640 |
| Early Stopping | Patience = 10 |
| Training Time | ~43 minutes |
| Inference Speed | **21.12 FPS (T4)** |
| Avg Inference Time | **47.35 ms/image** |

CONF_THRESHOLD = 0.5  
IOU_THRESHOLD = 0.5  

---

# Final Performance Results

## Validation Metrics

| Metric | Value |
|--------|--------|
| **mAP@50** | **0.9266** |
| **mAP@50–95** | **0.7958** |
| Precision | 0.8992 |
| Recall | 0.9167 |
| F1 Score | 0.9062 |

---

## Test Metrics (Official Evaluation)

| Metric | Value |
|--------|--------|
| **mAP@50** | **0.8788** |
| **mAP@50–95** | **0.7595** |
| Precision | 0.9333 |
| Recall | 0.8667 |
| F1 Score | 0.8970 |
| Class Error | 8.33% |

### Target Check

| Metric | Target | Result |
|--------|--------|--------|
| mAP@50 | > 0.70 | PASSED |
| mAP@50-95 | > 0.45 | PASSED |

---

# Per-Class Test Metrics

| Class | mAP@50-95 | mAP@50 | Precision | Recall | F1 |
|--------|-----------|--------|-----------|--------|----|
| **1**  | 0.8460 | 0.9760 | 1.00 | 0.83 | 0.91 |
| **2**  | 0.7939 | 1.00 | 1.00 | 1.00 | 1.00 |
| **5**  | **0.3650** | 0.4422 | 0.67 | 0.67 | 0.67 |
| **10** | **0.9337** | 1.00 | 1.00 | 1.00 | 1.00 |
| **20** | 0.8591 | 0.9760 | 1.00 | 0.83 | 0.91 |

---

# Error Analysis

## Strong Performing Classes

- **₹10** → Perfect detection (Precision = 1.0, Recall = 1.0)
- **₹2** → Perfect detection
- Stable localization (low bbox + GIoU loss)

## Slight Recall Drop

- ₹1 → Recall = 0.83
- ₹20 → Recall = 0.83

Some instances predicted as background.

## Weakest Class: ₹5

| Metric | Value |
|--------|--------|
| mAP@50-95 | **0.36** |
| Precision | 0.67 |
| Recall | 0.67 |

### Observed Issues

- Confused with ₹1
- Suppressed as background at higher confidence
- Fewer training samples (23 only)

### Likely Causes

- Visual similarity to ₹1
- Lighting glare
- Small dataset size
- Metallic reflection variance

---

# Confusion Matrix Insights

### At CONF=0.5
- Higher recall
- Some background confusion
- ₹5 often predicted as ₹1

### At CONF=0.8
- More conservative
- More detections suppressed
- Increased false negatives

Model is **high precision but slightly under-confident on ambiguous coins**.

---

# Cardinality Error

- cardinality_error_unscaled ≈ 247+


Indicates:
- Some extra predictions
- Some missed detections
- Typical behavior for small datasets with transformer detectors

---

# Failure Cases

- Overlapping Coins  
- Metallic glare / harsh lighting  
- Limited training diversity  
- Small dataset (≈155 annotations total)

---

# Free Tier Constraint Impact

- Batch size limited to 2
- Limited hyperparameter tuning
- No large augmentation pipeline
- Limited experimentation cycles
- 640 resolution cap

Despite constraints → achieved strong performance.

---

# Future Improvements

- Increase dataset to 300–500 images
- Add brightness / contrast / shadow augmentation
- Increase samples for class 5
- Train longer (80–120 epochs) on paid GPU
- Try image resolution = 800
- Apply class-weighted CE loss

---

# Inference Instructions

## Load Model

```python
model = RFDETRSmall(num_classes=6, pretrained=False)
real_model = model.model.model

in_features = real_model.class_embed.in_features
real_model.class_embed = nn.Linear(in_features, 6)

checkpoint = torch.load("final_6class_model.pth", map_location="cpu")
real_model.load_state_dict(checkpoint)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
real_model.to(device)
real_model.eval()
```

## Run Inference

```python
CONF_THRESHOLD = 0.5

img = Image.open("new_image.jpg").convert("RGB")
tensor = ToTensor()(img).unsqueeze(0).to(device)

with torch.no_grad():
    outputs = real_model(tensor)
```

## Output per detection:

* Bounding box (x1, y1, x2, y2)
* Class ID
* Confidence score

## Overall Performance

- ~155 annotations
- Free T4 GPU
- Batch size = 2
- Transformer detector

- Achieved:

  - mAP@50 = 0.8788 (Test)
  - mAP@50-95 = 0.7595 (Test)
  - 21 FPS on T4

This model is:

-  Suitable for academic / internship submission
- Strong technical portfolio project
- Needs more data for production-grade fintech deployment


# Public Colab Notebook

[RF DETR Coin Detection - Colab Notebook Link](https://drive.google.com/file/d/1W8SBJA6dK8N2XDzFNJ_loKPnTRLi2X2d/view?usp=drive_link)

- Includes:

  - Training pipeline
  - Evaluation
  - Confusion matrices
  - Batch inference
  - Metrics visualization
