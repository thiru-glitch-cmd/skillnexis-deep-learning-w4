"""Evaluate BaselineCNN and ImprovedCNN on the held-out test set."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.config import (
    BASELINE_MODEL_PATH,
    CLASSES,
    FIGURES_DIR,
    IMPROVED_MODEL_PATH,
    OUTPUTS_DIR,
    SPLITS_DIR,
)
from src.models import build_model, get_eval_transform


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, list[str]]:
    """Load a trained model from a saved .pth checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_name = ckpt["model_name"]
    classes = ckpt["classes"]
    model = build_model(model_name, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, classes


def predict_test_set(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on the test DataLoader and return (y_true, y_pred, y_probs)."""
    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.append(probs)

    return np.array(all_labels), np.array(all_preds), np.vstack(all_probs)


def plot_confusion_matrices(
    cm_baseline: np.ndarray,
    cm_improved: np.ndarray,
    acc_baseline: float,
    acc_improved: float,
    classes: list[str],
    out_path: Path,
) -> None:
    """Plot side-by-side confusion matrices for BaselineCNN and ImprovedCNN."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    labels_cap = [c.capitalize() for c in classes]

    sns.heatmap(
        cm_baseline,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels_cap,
        yticklabels=labels_cap,
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title(f"Baseline CNN\nTest Accuracy: {acc_baseline * 100:.2f}%")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(
        cm_improved,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=labels_cap,
        yticklabels=labels_cap,
        ax=axes[1],
        cbar=False,
    )
    axes[1].set_title(f"Improved CNN (MobileNetV2)\nTest Accuracy: {acc_improved * 100:.2f}%")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_failure_examples(
    failure_records: list[dict],
    out_path: Path,
    max_examples: int = 8,
) -> None:
    """Save a visual grid of misclassified test images with true/predicted labels and scores."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not failure_records:
        return

    # Sort by highest confidence among mistakes to highlight overconfident failures first
    sorted_failures = sorted(failure_records, key=lambda r: r["confidence"], reverse=True)[:max_examples]
    n = len(sorted_failures)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows))
    axes_arr = np.atleast_1d(axes).flatten()

    for idx, ax in enumerate(axes_arr):
        if idx < n:
            rec = sorted_failures[idx]
            with Image.open(rec["path"]) as img:
                ax.imshow(img.convert("RGB"))
            ax.set_title(
                f"True: {rec['true_label']}\n"
                f"Pred: {rec['pred_label']} ({rec['confidence'] * 100:.1f}%)\n"
                f"{Path(rec['path']).name}",
                fontsize=9,
                color="#b91c1c",
            )
        ax.axis("off")

    fig.suptitle("Improved CNN — Misclassified Test Examples (Highest-Confidence Errors)", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = ImageFolder(SPLITS_DIR / "test", transform=get_eval_transform())
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    baseline_model, classes = load_checkpoint_model(BASELINE_MODEL_PATH, device)
    improved_model, _ = load_checkpoint_model(IMPROVED_MODEL_PATH, device)

    if classes != CLASSES:
        raise ValueError(f"Expected classes {CLASSES}, got {classes}")

    y_true_b, y_pred_b, y_probs_b = predict_test_set(baseline_model, test_loader, device)
    y_true_i, y_pred_i, y_probs_i = predict_test_set(improved_model, test_loader, device)

    acc_b = float(accuracy_score(y_true_b, y_pred_b))
    acc_i = float(accuracy_score(y_true_i, y_pred_i))

    report_b = classification_report(y_true_b, y_pred_b, target_names=classes, output_dict=True, zero_division=0)
    report_i = classification_report(y_true_i, y_pred_i, target_names=classes, output_dict=True, zero_division=0)

    cm_b = confusion_matrix(y_true_b, y_pred_b)
    cm_i = confusion_matrix(y_true_i, y_pred_i)

    plot_confusion_matrices(cm_b, cm_i, acc_b, acc_i, classes, FIGURES_DIR / "confusion_matrices.png")

    # Collect failure examples from Improved CNN
    failure_records = []
    for idx, (img_path, true_idx) in enumerate(test_ds.samples):
        pred_idx = int(y_pred_i[idx])
        if pred_idx != true_idx:
            failure_records.append(
                {
                    "path": img_path,
                    "filename": Path(img_path).name,
                    "true_label": classes[true_idx],
                    "pred_label": classes[pred_idx],
                    "confidence": round(float(y_probs_i[idx, pred_idx]), 4),
                    "baseline_pred": classes[int(y_pred_b[idx])],
                    "baseline_confidence": round(float(y_probs_b[idx, int(y_pred_b[idx])]), 4),
                }
            )

    failure_records_sorted = sorted(failure_records, key=lambda r: r["confidence"], reverse=True)
    plot_failure_examples(failure_records_sorted, FIGURES_DIR / "failure_examples.png", max_examples=8)

    metrics = {
        "test_size": len(test_ds),
        "classes": classes,
        "baseline_cnn": {
            "test_accuracy": round(acc_b, 4),
            "classification_report": report_b,
            "confusion_matrix": cm_b.tolist(),
        },
        "improved_cnn": {
            "test_accuracy": round(acc_i, 4),
            "classification_report": report_i,
            "confusion_matrix": cm_i.tolist(),
        },
        "improved_failure_count": len(failure_records_sorted),
        "top_failure_examples": failure_records_sorted[:12],
    }

    metrics_path = OUTPUTS_DIR / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Test Set Evaluation Complete ===")
    print(f"Baseline CNN Test Accuracy: {acc_b * 100:.2f}%")
    print(f"Improved CNN Test Accuracy: {acc_i * 100:.2f}%")
    print(f"Improved CNN Misclassified: {len(failure_records_sorted)} / {len(test_ds)}")
    print(f"Metrics saved to:           {metrics_path}")


if __name__ == "__main__":
    main()
