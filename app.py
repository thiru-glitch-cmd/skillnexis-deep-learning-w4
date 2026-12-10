"""Gradio web application for the Waste Image Classification System."""

import json
from pathlib import Path

import gradio as gr
from PIL import Image

from src.config import FIGURES_DIR, OUTPUTS_DIR, SPLITS_DIR
from src.predict import WasteClassifier

CLASSIFIER = WasteClassifier()


def load_evaluation_summary() -> str:
    """Build a concise markdown summary from evaluation_metrics.json."""
    metrics_path = OUTPUTS_DIR / "evaluation_metrics.json"
    if not metrics_path.exists():
        return "Evaluation metrics not found. Run `python -m src.evaluate` first."

    with open(metrics_path, "r", encoding="utf-8") as f:
        m = json.load(f)

    b_acc = m["baseline_cnn"]["test_accuracy"] * 100
    i_acc = m["improved_cnn"]["test_accuracy"] * 100
    test_size = m["test_size"]
    failures = m["improved_failure_count"]

    rows = []
    for cls in m["classes"]:
        b_f1 = m["baseline_cnn"]["classification_report"][cls]["f1-score"] * 100
        i_f1 = m["improved_cnn"]["classification_report"][cls]["f1-score"] * 100
        support = int(m["improved_cnn"]["classification_report"][cls]["support"])
        rows.append(f"| {cls.capitalize()} | {support} | {b_f1:.1f}% | {i_f1:.1f}% |")

    table = "\n".join(rows)
    return (
        f"### Held-Out Test Set Performance ({test_size} deduplicated images)\n"
        f"- **Baseline CNN (3-layer from scratch, no augmentation):** `{b_acc:.2f}%` test accuracy\n"
        f"- **Improved CNN (MobileNetV2 + augmentation + CosineLR):** `{i_acc:.2f}%` test accuracy "
        f"(`{failures}` misclassified images)\n\n"
        f"| Category | Test Samples | Baseline F1 | Improved F1 |\n"
        f"|---|---:|---:|---:|\n"
        f"{table}"
    )


def collect_example_images() -> list[list[str]]:
    """Collect one representative test image per waste category for quick demo."""
    examples = []
    test_dir = SPLITS_DIR / "test"
    if not test_dir.exists():
        return examples

    for cls_dir in sorted(test_dir.iterdir()):
        if cls_dir.is_dir():
            imgs = sorted(cls_dir.glob("*.jpg"))
            if imgs:
                examples.append([str(imgs[0])])
    return examples


def classify_image(image: Image.Image | None) -> tuple[dict[str, float], dict[str, float], str]:
    """Run both Baseline CNN and Improved CNN on an uploaded image."""
    if image is None:
        return {}, {}, "Please upload or select a waste image to classify."

    results = CLASSIFIER.compare(image)
    base = results["baseline"]
    imp = results["improved"]

    agreement = (
        "Both models **agree** on this prediction."
        if base["predicted_class"] == imp["predicted_class"]
        else "The models **disagree** — inspect the image carefully."
    )

    summary_md = (
        f"### Prediction Comparison\n"
        f"- **Improved CNN:** `{imp['predicted_class'].upper()}` "
        f"(model score: **{imp['confidence'] * 100:.2f}%**)\n"
        f"- **Baseline CNN:** `{base['predicted_class'].upper()}` "
        f"(model score: **{base['confidence'] * 100:.2f}%**)\n"
        f"- {agreement}\n\n"
        f"> **Important:** Model scores are softmax probabilities over the 5 trained categories "
        f"(`cardboard`, `glass`, `metal`, `paper`, `plastic`) — **they do not guarantee correctness**. "
        f"A model can output a high score on visually ambiguous items (e.g., clear plastic vs. glass, "
        f"shiny paper vs. metal) or out-of-distribution photos."
    )
    return imp["scores"], base["scores"], summary_md


def build_demo() -> gr.Blocks:
    """Create the Gradio Blocks application."""
    with gr.Blocks(title="Waste Image Classification System") as demo:
        gr.Markdown(
            "# Waste Image Classification System\n"
            "Classify waste images into **5 categories** (`cardboard`, `glass`, `metal`, `paper`, `plastic`) "
            "and compare a **Baseline CNN** against an **Improved CNN (MobileNetV2)**.\n\n"
            "*Uploaded images use the exact same `224x224` resize and ImageNet normalization applied during training.*"
        )

        with gr.Tabs():
            with gr.Tab("Classify Waste Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_image = gr.Image(type="pil", label="Upload Waste Image")
                        classify_btn = gr.Button("Classify Image", variant="primary")
                    with gr.Column(scale=1):
                        improved_label = gr.Label(
                            num_top_classes=5,
                            label="Improved CNN (MobileNetV2 + Augmentation) — Predicted Category & Score",
                        )
                        baseline_label = gr.Label(
                            num_top_classes=5,
                            label="Baseline CNN (From Scratch) — Predicted Category & Score",
                        )

                comparison_md = gr.Markdown(
                    "> **Note:** Model scores represent relative softmax confidence among the 5 classes "
                    "and **do not guarantee correctness**."
                )

                examples = collect_example_images()
                if examples:
                    gr.Examples(
                        examples=examples,
                        inputs=[input_image],
                        outputs=[improved_label, baseline_label, comparison_md],
                        fn=classify_image,
                        cache_examples=False,
                        label="Sample Held-Out Test Images (Click to Try)",
                    )

                classify_btn.click(
                    fn=classify_image,
                    inputs=[input_image],
                    outputs=[improved_label, baseline_label, comparison_md],
                )

            with gr.Tab("Model Comparison & Error Analysis"):
                gr.Markdown(load_evaluation_summary())

                cm_path = FIGURES_DIR / "confusion_matrices.png"
                curves_path = FIGURES_DIR / "training_curves.png"
                failures_path = FIGURES_DIR / "failure_examples.png"

                with gr.Row():
                    if cm_path.exists():
                        gr.Image(value=str(cm_path), label="Confusion Matrices (Test Set)", interactive=False)
                    if curves_path.exists():
                        gr.Image(value=str(curves_path), label="Training & Validation Curves", interactive=False)

                if failures_path.exists():
                    gr.Image(
                        value=str(failures_path),
                        label="Failure Examples (Highest-Confidence Misclassifications)",
                        interactive=False,
                    )

                gr.Markdown(
                    "### Model Limitations & Why Scores Do Not Guarantee Correctness\n"
                    "1. **Softmax Overconfidence:** Softmax forces probabilities to sum to 1.0 across the 5 known "
                    "classes, so an out-of-distribution object (e.g., food waste or electronics) will still receive a "
                    "confident score for one of the 5 waste categories.\n"
                    "2. **Material Ambiguity:** Transparent plastic bottles and clear glass jars share strong visual "
                    "highlights and reflections, leading to occasional high-confidence swaps.\n"
                    "3. **Dataset Domain Bias:** TrashNet images are mostly single objects photographed on clean, "
                    "bright studio backgrounds; cluttered real-world bins or dim lighting can degrade accuracy."
                )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860)
