# Waste Image Classification System (Week 4 Major Project)

An end-to-end deep learning application that classifies waste images into **5 categories** (`cardboard`, `glass`, `metal`, `paper`, `plastic`), prevents cross-split data leakage via exact + perceptual deduplication, compares a **Baseline CNN** against an **Improved CNN (MobileNetV2)**, and provides an interactive **Gradio** web interface.

---

## Project Structure

```text
week4/
├── app.py                     # Gradio web application (upload, compare models, view error analysis)
├── requirements.txt           # Python dependencies
├── README.md                  # Setup, usage, and model download instructions
├── EVALUATION_REPORT.md       # Assignment 4 final evaluation report
├── DEMO_SCRIPT.md             # 2-3 minute demonstration walkthrough
├── src/
│   ├── config.py              # Central paths, classes, preprocessing constants, hyperparameters
│   ├── prepare_data.py        # Dataset extraction, MD5 + dHash deduplication, stratified split
│   ├── models.py              # BaselineCNN, ImprovedCNN, and shared preprocessing transforms
│   ├── train.py               # Training loop, checkpoint saving, and learning curve plots
│   ├── evaluate.py            # Test-set metrics, confusion matrices, and failure examples grid
│   └── predict.py             # Reusable WasteClassifier and CLI inference tool
├── data/
│   ├── raw/                   # Raw TrashNet zip & extracted folders
│   └── splits/                # Deduplicated train / val / test image folders
├── models/
│   ├── baseline_cnn.pth       # Saved BaselineCNN checkpoint (72.33% test acc)
│   └── improved_cnn.pth       # Saved ImprovedCNN checkpoint (93.66% test acc)
└── outputs/
    ├── dataset_summary.json
    ├── training_history.json
    ├── evaluation_metrics.json
    └── figures/
        ├── dataset_distribution.png
        ├── training_curves.png
        ├── confusion_matrices.png
        └── failure_examples.png
```

---

## Setup & Installation

```bash
pip install -r requirements.txt
```

## Trained Models & Dataset

- **Dataset:** TrashNet (`garythung/trashnet`, `dataset-resized.zip`) — 5 selected classes (`cardboard`, `glass`, `metal`, `paper`, `plastic`), deduplicated from 2,390 raw images down to **2,310 clean images** (`1,617` train / `346` val / `347` test) with **0 cross-split leakage**.
- **Pre-trained Checkpoints Included:** `models/baseline_cnn.pth` and `models/improved_cnn.pth` are already saved in `models/`.
- **To Re-download Dataset & Retrain from Scratch:**
  ```bash
  python -c "import requests; r = requests.get('https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip'); open('data/raw/dataset-resized.zip','wb').write(r.content)"
  python -m src.prepare_data
  python -m src.train
  python -m src.evaluate
  ```

## Running Predictions & the Gradio Interface

### 1. Launch the Gradio Web App
```bash
python app.py
```
Then open `http://127.0.0.1:7860` in your browser. The app includes:
- **Classify Waste Image:** Upload any image (or click a sample test image), apply the exact `224x224` ImageNet-normalized preprocessing from training, and compare **Improved CNN** vs. **Baseline CNN** predictions and scores side by side.
- **Model Comparison & Error Analysis:** View per-class F1 scores, confusion matrices, training/validation curves, failure examples, and model limitations.

### 2. Run CLI Inference on a Single Image
```bash
python -m src.predict --image data/splits/test/plastic/plastic1.jpg
```

---

## Key Results Summary

| Model | Preprocessing & Augmentation | Best Val Acc | Test Acc |
|---|---|---:|---:|
| **Baseline CNN** (3-layer from scratch) | Resize(224) + Normalize only | 71.10% | **72.33%** |
| **Improved CNN** (MobileNetV2 + CosineLR) | Resize/Crop + Flip + Rotation + ColorJitter | 95.38% | **93.66%** |

> **Note on Model Scores:** Softmax scores represent relative confidence across the 5 trained classes and **do not guarantee correctness**. Visually ambiguous items (e.g., clear plastic vs. glass) or out-of-distribution objects can still receive high confidence scores. See [EVALUATION_REPORT.md](EVALUATION_REPORT.md) for full error analysis.
