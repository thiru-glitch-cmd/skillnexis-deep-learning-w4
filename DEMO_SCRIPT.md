# 2–3 Minute Demonstration Script

## 0:00 – 0:30 | Problem & Dataset Hygiene
- Introduce the **Waste Image Classification System** covering 5 categories: `cardboard`, `glass`, `metal`, `paper`, and `plastic` from TrashNet.
- Highlight `src/prepare_data.py`: before splitting, exact MD5 hashing removed **3** duplicates and 64-bit perceptual dHash removed **77** near-duplicates (80 total), leaving **2,310 clean images** split 70/15/15 (`1,617` train / `346` val / `347` test) with **zero cross-split leakage**.

## 0:30 – 1:15 | Baseline vs. Improved CNN
- Show `outputs/figures/training_curves.png` and `outputs/figures/confusion_matrices.png`:
  - **Baseline CNN** (3-layer from scratch, no augmentation): **72.33%** test accuracy (struggles with `metal` at 47.5% recall).
  - **Improved CNN** (MobileNetV2 + data augmentation + label smoothing + CosineAnnealingLR): **93.66%** test accuracy (+21.33 pp).

## 1:15 – 2:15 | Live Gradio Demo (`python app.py`)
- Open `http://127.0.0.1:7860`.
- Click a sample `plastic` or `glass` test image (or upload a new image) and click **Classify Image**.
- Point out that the exact same `224x224` resize + ImageNet normalization from training is applied, and compare the **Improved CNN** vs. **Baseline CNN** predicted category and softmax scores side by side.

## 2:15 – 2:45 | Error Analysis & Why Scores Do Not Guarantee Correctness
- Switch to the **Model Comparison & Error Analysis** tab in Gradio.
- Show `outputs/figures/failure_examples.png` (e.g., `cardboard286.jpg` misclassified as `paper` with `90.63%` confidence, `plastic177.jpg` as `glass` with `85.62%`).
- Explain the key limitation: **softmax probabilities sum to 100% across 5 closed-world classes, so high scores do not guarantee correctness**—especially on reflective/transparent materials or out-of-distribution backgrounds.
