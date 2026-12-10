"""Inference utilities for running waste classification on new images."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.config import BASELINE_MODEL_PATH, IMPROVED_MODEL_PATH
from src.models import build_model


class WasteClassifier:
    """Loads saved CNN checkpoints and runs consistent preprocessing + prediction."""

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.models: dict[str, torch.nn.Module] = {}
        self.classes: list[str] = []
        self.transform: transforms.Compose | None = None

        self._load_model("baseline", BASELINE_MODEL_PATH)
        self._load_model("improved", IMPROVED_MODEL_PATH)

    def _load_model(self, key: str, checkpoint_path: Path) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {checkpoint_path}. Run `python -m src.train` first."
            )

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        classes = ckpt["classes"]
        if not self.classes:
            self.classes = classes

        if self.transform is None:
            image_size = ckpt["image_size"]
            mean = ckpt["mean"]
            std = ckpt["std"]
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )

        model = build_model(ckpt["model_name"], num_classes=len(classes), pretrained=False).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.models[key] = model

    def predict(self, image: Image.Image, model_key: str = "improved") -> dict:
        """Predict waste category and class probabilities for a PIL Image."""
        if model_key not in self.models:
            raise ValueError(f"Unknown model_key '{model_key}'. Choose from {list(self.models.keys())}")
        if self.transform is None:
            raise RuntimeError("Preprocessing transform not initialized.")

        rgb_image = image.convert("RGB")
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.models[model_key](tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        scores = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)}
        best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        return {
            "predicted_class": self.classes[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "scores": scores,
        }

    def compare(self, image: Image.Image) -> dict[str, dict]:
        """Run both Baseline CNN and Improved CNN on the same image."""
        return {
            "baseline": self.predict(image, model_key="baseline"),
            "improved": self.predict(image, model_key="improved"),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a waste image using saved CNN models.")
    parser.add_argument("--image", type=Path, required=True, help="Path to an input image.")
    args = parser.parse_args()

    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    classifier = WasteClassifier()
    with Image.open(args.image) as img:
        results = classifier.compare(img)

    for name, res in results.items():
        print(
            f"[{name.upper()}] Predicted: {res['predicted_class']} "
            f"(score={res['confidence'] * 100:.2f}%)"
        )
        for cls, score in sorted(res["scores"].items(), key=lambda kv: kv[1], reverse=True):
            print(f"   - {cls:10s}: {score * 100:.2f}%")


if __name__ == "__main__":
    main()
