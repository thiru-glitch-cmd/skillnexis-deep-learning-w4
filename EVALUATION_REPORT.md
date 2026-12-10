# Assignment 4: Final Model Evaluation Report
## Waste Image Classification System

---

## 1. Dataset Source, Deduplication, Class Distribution, and Split Sizes

- **Source:** [TrashNet](https://huggingface.co/datasets/garythung/trashnet) (`dataset-resized.zip`)
- **Selected Categories (5):** `cardboard`, `glass`, `metal`, `paper`, `plastic`
- **Deduplication Pipeline (`src/prepare_data.py`):**
  1. **Exact Duplicate Removal (MD5):** Removed **3** exact file duplicates (`metal`: 1, `plastic`: 2).
  2. **Near-Duplicate Removal (64-bit dHash, Hamming distance <= 4):** Removed **77** visually near-identical images (`cardboard`: 8, `glass`: 8, `metal`: 6, `paper`: 39, `plastic`: 16).
  3. **Leakage Verification:** Post-split verification confirmed **0 exact** and **0 near-duplicate** overlaps across `train`, `val`, and `test`.

| Category | Raw Images | Exact Dup. Removed | Near Dup. Removed | Clean Total | Train (70%) | Val (15%) | Test (15%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cardboard | 403 | 0 | 8 | 395 | 276 | 60 | 59 |
| Glass | 501 | 0 | 8 | 493 | 345 | 74 | 74 |
| Metal | 410 | 1 | 6 | 403 | 282 | 60 | 61 |
| Paper | 594 | 0 | 39 | 555 | 389 | 83 | 83 |
| Plastic | 482 | 2 | 16 | 464 | 325 | 69 | 70 |
| **Total** | **2,390** | **3** | **77** | **2,310** | **1,617** | **346** | **347** |

![Dataset Distribution](outputs/figures/dataset_distribution.png)

---

## 2. Model Configurations Compared

All images are resized to `224x224` and normalized with ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

| Aspect | Baseline CNN (`baseline_cnn`) | Improved CNN (`improved_cnn`) |
|---|---|---|
| Architecture | 3-block Conv-ReLU-MaxPool + AdaptiveAvgPool + 2-layer MLP (from scratch) | Pretrained `MobileNetV2` (`features[:10]` frozen) + Dropout(0.3)-Linear(256)-ReLU-BatchNorm1d-Dropout(0.2)-Linear(5) |
| Parameters | 155,429 trainable (155,429 total) | 2,368,517 trainable (2,553,605 total) |
| Training Augmentation | None (deterministic resize + normalize) | `RandomResizedCrop(0.8–1.0)`, `RandomHorizontalFlip`, `RandomRotation(15°)`, `ColorJitter(0.2)` |
| Loss & Regularization | Standard `CrossEntropyLoss` | `CrossEntropyLoss(label_smoothing=0.05)`, Dropout + BatchNorm + Weight Decay (`1e-4`) |
| Optimizer & Schedule | `Adam(lr=1e-3)` for 12 epochs | `AdamW(lr=3e-4)` + `CosineAnnealingLR` for 10 epochs |
| Training Time (CPU) | 591.05s (~9.9 min) | 1,288.19s (~21.5 min) |
| Best Validation Accuracy | **71.10%** (Epoch 11) | **95.38%** (Epoch 9) |
| **Held-Out Test Accuracy** | **72.33%** | **93.66%** (+21.33 pp) |

---

## 3. Training and Validation Graphs

![Training and Validation Curves](outputs/figures/training_curves.png)

**Observations:**
- **Baseline CNN** improves steadily up to Epoch 11 (`71.10%` val accuracy) and begins overfitting on Epoch 12 (`78.79%` train vs. `67.34%` val accuracy, val loss rising from `0.8310` to `0.9562`).
- **Improved CNN** converges rapidly due to ImageNet-pretrained representations and stabilizes smoothly with `CosineAnnealingLR` and data augmentation, reaching `95.38%` validation accuracy at Epoch 9 without late-epoch divergence.

---

## 4. Final Test Accuracy and Per-Class Results

Evaluated on the **347** held-out, deduplicated test images:

### Per-Class Metrics Comparison

| Category | Test Support | Baseline Precision | Baseline Recall | Baseline F1 | Improved Precision | Improved Recall | Improved F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cardboard | 59 | 93.6% | 74.6% | 83.0% | 100.0% | 94.9% | **97.4%** |
| Glass | 74 | 60.4% | 82.4% | 69.7% | 91.9% | 91.9% | **91.9%** |
| Metal | 61 | 78.4% | 47.5% | 59.2% | 90.0% | 88.5% | **89.3%** |
| Paper | 83 | 75.3% | 80.7% | 77.9% | 92.2% | 100.0% | **96.0%** |
| Plastic | 70 | 68.5% | 71.4% | 69.9% | 95.5% | 91.4% | **93.4%** |
| **Macro Avg** | **347** | **75.2%** | **71.3%** | **72.0%** | **93.9%** | **93.4%** | **93.6%** |
| **Weighted Avg / Accuracy** | **347** | **74.4%** | **72.3%** | **72.1%** | **93.7%** | **93.7%** | **93.7%** |

![Confusion Matrices](outputs/figures/confusion_matrices.png)

- **Baseline CNN** struggled most with **metal** (`47.5%` recall — 18 metal items misclassified as glass) and **glass** (`60.4%` precision).
- **Improved CNN** reduced total test errors to **22 / 347** (`93.66%` accuracy), achieving **100% recall on paper** and **100% precision on cardboard**.

---

## 5. Failure Examples, Model Limitations, and Suggested Improvements

### Highest-Confidence Failure Examples (Improved CNN)

![Failure Examples](outputs/figures/failure_examples.png)

Selected misclassified test samples from `outputs/evaluation_metrics.json`:

| Filename | True Label | Improved Pred | Improved Score | Baseline Pred | Likely Cause |
|---|---|---|---:|---|---|
| `cardboard286.jpg` | `cardboard` | `paper` | 90.63% | `metal` (71.63%) | Flat, light-colored cardboard surface resembles thick paper sheet |
| `cardboard33.jpg` | `cardboard` | `paper` | 88.28% | `glass` (76.59%) | Smooth texture and bright lighting mask corrugated cardboard edges |
| `metal338.jpg` | `metal` | `glass` | 87.92% | `glass` (95.34%) | Specular metallic reflections mimic transparent/reflective glass |
| `plastic177.jpg` | `plastic` | `glass` | 85.62% | `plastic` (56.31%) | Clear plastic bottle shares transparency and specular highlights with glass |
| `glass274.jpg` | `glass` | `metal` | 77.66% | `glass` (64.87%) | Dark/metallic-looking reflections on glass bottle |
| `glass102.jpg` | `glass` | `plastic` | 75.93% | `glass` (77.72%) | Clear bottle shape and highlights ambiguous between glass and plastic |

### Why Model Scores Do Not Guarantee Correctness
1. **Closed-World Softmax Assumption:** Softmax forces probabilities over the 5 known classes to sum to `100%`. Any out-of-distribution image (e.g., organic waste, fabric, or a cluttered scene) will still produce a seemingly confident prediction among the 5 classes.
2. **Overconfident Ambiguity:** As shown above (`cardboard286.jpg` at `90.63%`, `metal338.jpg` at `87.92%`, `plastic177.jpg` at `85.62%`), neural networks can assign high softmax scores to incorrect classes when visual cues (specular highlights, flat matte textures) overlap across materials.
3. **Domain Shift:** TrashNet consists mostly of isolated, centered objects on clean, bright backgrounds. Real-world recycling bins with multiple overlapping items, dirt, or dim lighting can significantly reduce accuracy.

### Suggested Improvements
1. **Confidence Calibration & Rejection Threshold:** Apply temperature scaling on the validation set and flag predictions below a calibrated confidence threshold (or high entropy) as `"Uncertain / Needs Human Review"`.
2. **Hard-Negative & Specular Augmentation:** Add targeted training data for clear plastic vs. clear glass and flat cardboard vs. kraft paper, plus stronger lighting/contrast augmentations.
3. **In-the-Wild Data Collection:** Fine-tune on multi-object, cluttered-background waste datasets (e.g., TACO) or add a 6th `"other / unknown"` class for out-of-distribution robustness.
4. **Ensemble or Higher-Resolution Input:** Evaluate `EfficientNet-B0` / `ConvNeXt-Tiny` at `320x320` to better preserve fine cardboard corrugation and plastic/glass surface cues.
