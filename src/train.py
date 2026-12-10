"""Train BaselineCNN and ImprovedCNN on the deduplicated waste dataset."""

import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.config import (
    BASELINE_EPOCHS,
    BASELINE_LR,
    BASELINE_MODEL_PATH,
    BATCH_SIZE,
    CLASSES,
    FIGURES_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMPROVED_EPOCHS,
    IMPROVED_LR,
    IMPROVED_MODEL_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    SEED,
    SPLITS_DIR,
)
from src.models import build_model, get_eval_transform, get_train_transform


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_dataloaders(augment_train: bool) -> tuple[DataLoader, DataLoader, list[str]]:
    """Build train and validation DataLoaders from data/splits."""
    train_ds = ImageFolder(SPLITS_DIR / "train", transform=get_train_transform(augment=augment_train))
    val_ds = ImageFolder(SPLITS_DIR / "val", transform=get_eval_transform())

    if train_ds.classes != CLASSES:
        raise ValueError(f"Expected classes {CLASSES}, got {train_ds.classes}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, train_ds.classes


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def train_configuration(
    model_name: str,
    epochs: int,
    lr: float,
    augment_train: bool,
    checkpoint_path: Path,
    device: torch.device,
) -> dict:
    """Train a single model configuration and save the best checkpoint."""
    print(f"\n=== Training {model_name} (epochs={epochs}, lr={lr}, augment={augment_train}) ===")
    set_seed(SEED)
    train_loader, val_loader, classes = create_dataloaders(augment_train=augment_train)

    model = build_model(model_name, num_classes=len(classes), pretrained=True).to(device)

    if model_name == "improved_cnn":
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = None

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "best_val_acc": 0.0,
        "best_epoch": 0,
        "training_seconds": 0.0,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }

    best_val_acc = -1.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)
        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        elapsed = time.time() - t0
        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            history["best_val_acc"] = round(best_val_acc, 4)
            history["best_epoch"] = epoch
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                    "best_val_acc": best_val_acc,
                    "best_epoch": epoch,
                },
                checkpoint_path,
            )

    history["training_seconds"] = round(time.time() - start_time, 2)
    print(f"[INFO] Saved best {model_name} checkpoint (val_acc={best_val_acc:.4f}) to {checkpoint_path}")
    return history


def plot_training_curves(histories: dict[str, dict], out_path: Path) -> None:
    """Plot training and validation loss/accuracy curves for both models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    configs = [
        ("baseline_cnn", "Baseline CNN (From Scratch, No Aug)"),
        ("improved_cnn", "Improved CNN (MobileNetV2 + Aug + CosineLR)"),
    ]

    for col, (key, title) in enumerate(configs):
        h = histories[key]
        epochs = range(1, len(h["train_loss"]) + 1)

        # Loss subplot
        ax_loss = axes[0, col]
        ax_loss.plot(epochs, h["train_loss"], marker="o", label="Train Loss", color="#2563eb")
        ax_loss.plot(epochs, h["val_loss"], marker="s", label="Val Loss", color="#dc2626")
        ax_loss.set_title(f"{title}\nLoss Curve")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Cross-Entropy Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.4)
        ax_loss.legend()

        # Accuracy subplot
        ax_acc = axes[1, col]
        ax_acc.plot(epochs, [a * 100 for a in h["train_acc"]], marker="o", label="Train Acc", color="#2563eb")
        ax_acc.plot(epochs, [a * 100 for a in h["val_acc"]], marker="s", label="Val Acc", color="#10b981")
        ax_acc.set_title(f"{title}\nAccuracy Curve (Best Val: {h['best_val_acc'] * 100:.1f}%)")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.set_ylim(0, 100)
        ax_acc.grid(True, linestyle="--", alpha=0.4)
        ax_acc.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training on device: {device}")

    histories = {}
    histories["baseline_cnn"] = train_configuration(
        model_name="baseline_cnn",
        epochs=BASELINE_EPOCHS,
        lr=BASELINE_LR,
        augment_train=False,
        checkpoint_path=BASELINE_MODEL_PATH,
        device=device,
    )
    histories["improved_cnn"] = train_configuration(
        model_name="improved_cnn",
        epochs=IMPROVED_EPOCHS,
        lr=IMPROVED_LR,
        augment_train=True,
        checkpoint_path=IMPROVED_MODEL_PATH,
        device=device,
    )

    history_path = OUTPUTS_DIR / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)

    plot_training_curves(histories, FIGURES_DIR / "training_curves.png")
    print(f"\n[INFO] Training history saved to {history_path}")


if __name__ == "__main__":
    main()
