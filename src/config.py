"""Central configuration for the Waste Image Classification System."""

from pathlib import Path

# Root paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_ZIP_PATH = RAW_DIR / "dataset-resized.zip"
EXTRACTED_DIR = RAW_DIR / "dataset-resized"
SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Selected 5 waste categories (from TrashNet)
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]
NUM_CLASSES = len(CLASSES)

# Reproducibility
SEED = 42

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Deduplication thresholds
DHASH_SIZE = 8
DHASH_HAMMING_THRESHOLD = 4  # Near-duplicate threshold (out of 64 bits)

# Shared image preprocessing constants (used identically in training & inference)
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Training hyperparameters
BATCH_SIZE = 32
BASELINE_EPOCHS = 12
BASELINE_LR = 1e-3
IMPROVED_EPOCHS = 10
IMPROVED_LR = 3e-4

# Checkpoint paths
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_cnn.pth"
IMPROVED_MODEL_PATH = MODELS_DIR / "improved_cnn.pth"
