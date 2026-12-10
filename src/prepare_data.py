"""Dataset extraction, deduplication, stratified splitting, and leakage verification."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import (
    CLASSES,
    DHASH_HAMMING_THRESHOLD,
    DHASH_SIZE,
    EXTRACTED_DIR,
    FIGURES_DIR,
    OUTPUTS_DIR,
    RAW_DIR,
    RAW_ZIP_PATH,
    SEED,
    SPLITS_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_md5(file_path: Path) -> str:
    """Compute MD5 hex digest of a file."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image_path: Path, hash_size: int = DHASH_SIZE) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) for an image."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    hash_int = 0
    for bit in diff.flatten():
        hash_int = (hash_int << 1) | int(bit)
    return hash_int


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (h1 ^ h2).bit_count()


def extract_dataset() -> Path:
    """Extract dataset-resized.zip if not already extracted."""
    if EXTRACTED_DIR.exists() and any(EXTRACTED_DIR.iterdir()):
        print(f"[INFO] Dataset already extracted at {EXTRACTED_DIR}")
        return EXTRACTED_DIR

    if not RAW_ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset zip not found at {RAW_ZIP_PATH}. "
            "Download dataset-resized.zip from garythung/trashnet first."
        )

    print(f"[INFO] Extracting {RAW_ZIP_PATH} to {RAW_DIR}...")
    with zipfile.ZipFile(RAW_ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DIR)
    return EXTRACTED_DIR


def collect_and_deduplicate(source_root: Path) -> tuple[list[dict], dict]:
    """Collect images for selected classes and remove exact + near duplicates."""
    seen_md5: dict[str, Path] = {}
    seen_dhashes: list[tuple[int, str, Path]] = []

    clean_records: list[dict] = []
    stats = {
        "raw_counts": {c: 0 for c in CLASSES},
        "exact_duplicates_removed": {c: 0 for c in CLASSES},
        "near_duplicates_removed": {c: 0 for c in CLASSES},
        "corrupt_images_removed": {c: 0 for c in CLASSES},
        "clean_counts": {c: 0 for c in CLASSES},
    }

    for cls in CLASSES:
        cls_dir = source_root / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Expected class directory not found: {cls_dir}")

        image_paths = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        stats["raw_counts"][cls] = len(image_paths)

        for img_path in image_paths:
            # Verify image is readable
            try:
                with Image.open(img_path) as img:
                    img.verify()
            except Exception:
                stats["corrupt_images_removed"][cls] += 1
                continue

            md5_hash = compute_md5(img_path)
            if md5_hash in seen_md5:
                stats["exact_duplicates_removed"][cls] += 1
                continue

            dhash = compute_dhash(img_path)
            is_near_dup = any(
                hamming_distance(dhash, prev_hash) <= DHASH_HAMMING_THRESHOLD
                for prev_hash, _, _ in seen_dhashes
            )
            if is_near_dup:
                stats["near_duplicates_removed"][cls] += 1
                continue

            seen_md5[md5_hash] = img_path
            seen_dhashes.append((dhash, cls, img_path))
            stats["clean_counts"][cls] += 1
            clean_records.append(
                {
                    "path": img_path,
                    "label": cls,
                    "md5": md5_hash,
                    "dhash": dhash,
                }
            )

    return clean_records, stats


def create_stratified_splits(records: list[dict]) -> dict[str, list[dict]]:
    """Split clean records into stratified train / val / test sets."""
    labels = [r["label"] for r in records]
    train_recs, temp_recs = train_test_split(
        records,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=labels,
        random_state=SEED,
    )

    temp_labels = [r["label"] for r in temp_recs]
    relative_test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_recs, test_recs = train_test_split(
        temp_recs,
        test_size=relative_test_size,
        stratify=temp_labels,
        random_state=SEED,
    )
    return {"train": train_recs, "val": val_recs, "test": test_recs}


def verify_no_cross_split_leakage(splits: dict[str, list[dict]]) -> dict[str, int]:
    """Verify zero exact or near-duplicate leakage across train, val, and test."""
    leakage_report = {"exact_cross_split_overlap": 0, "near_cross_split_overlap": 0}
    split_names = ["train", "val", "test"]

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            md5_1 = {r["md5"] for r in splits[s1]}
            md5_2 = {r["md5"] for r in splits[s2]}
            leakage_report["exact_cross_split_overlap"] += len(md5_1 & md5_2)

            dhashes_1 = [r["dhash"] for r in splits[s1]]
            dhashes_2 = [r["dhash"] for r in splits[s2]]
            for h1 in dhashes_1:
                for h2 in dhashes_2:
                    if hamming_distance(h1, h2) <= DHASH_HAMMING_THRESHOLD:
                        leakage_report["near_cross_split_overlap"] += 1

    if any(v > 0 for v in leakage_report.values()):
        raise RuntimeError(f"Cross-split leakage detected: {leakage_report}")
    return leakage_report


def materialize_splits(splits: dict[str, list[dict]]) -> dict[str, dict[str, int]]:
    """Copy split images into data/splits/{train,val,test}/{class}."""
    if SPLITS_DIR.exists():
        shutil.rmtree(SPLITS_DIR)

    split_counts: dict[str, dict[str, int]] = {}
    for split_name, recs in splits.items():
        split_counts[split_name] = {c: 0 for c in CLASSES}
        for cls in CLASSES:
            (SPLITS_DIR / split_name / cls).mkdir(parents=True, exist_ok=True)

        for rec in recs:
            src: Path = rec["path"]
            cls: str = rec["label"]
            dst = SPLITS_DIR / split_name / cls / src.name
            shutil.copy2(src, dst)
            split_counts[split_name][cls] += 1

    return split_counts


def plot_dataset_distribution(split_counts: dict[str, dict[str, int]], out_path: Path) -> None:
    """Save a grouped bar chart of class distribution across train/val/test."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(CLASSES))
    width = 0.25

    train_vals = [split_counts["train"][c] for c in CLASSES]
    val_vals = [split_counts["val"][c] for c in CLASSES]
    test_vals = [split_counts["test"][c] for c in CLASSES]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width, train_vals, width, label="Train (70%)", color="#2563eb")
    bars2 = ax.bar(x, val_vals, width, label="Validation (15%)", color="#f59e0b")
    bars3 = ax.bar(x + width, test_vals, width, label="Test (15%)", color="#10b981")

    ax.set_xlabel("Waste Category")
    ax.set_ylabel("Number of Images")
    ax.set_title("Deduplicated TrashNet Dataset Distribution Across Splits")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CLASSES])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    source_root = extract_dataset()
    clean_records, dedup_stats = collect_and_deduplicate(source_root)
    splits = create_stratified_splits(clean_records)
    leakage_report = verify_no_cross_split_leakage(splits)
    split_counts = materialize_splits(splits)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "source": "TrashNet (garythung/trashnet, dataset-resized.zip)",
        "selected_classes": CLASSES,
        "seed": SEED,
        "dhash_hamming_threshold": DHASH_HAMMING_THRESHOLD,
        "deduplication": dedup_stats,
        "split_counts": split_counts,
        "split_totals": {k: sum(v.values()) for k, v in split_counts.items()},
        "total_clean_images": len(clean_records),
        "leakage_verification": leakage_report,
    }

    summary_path = OUTPUTS_DIR / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_dataset_distribution(split_counts, FIGURES_DIR / "dataset_distribution.png")

    print("\n=== Dataset Preparation Complete ===")
    print(f"Total raw images (5 classes): {sum(dedup_stats['raw_counts'].values())}")
    print(f"Exact duplicates removed:     {sum(dedup_stats['exact_duplicates_removed'].values())}")
    print(f"Near duplicates removed:      {sum(dedup_stats['near_duplicates_removed'].values())}")
    print(f"Total clean images:           {summary['total_clean_images']}")
    print(f"Split totals:                 {summary['split_totals']}")
    print(f"Cross-split leakage:          {leakage_report}")
    print(f"Summary saved to:             {summary_path}")


if __name__ == "__main__":
    main()
