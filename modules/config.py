
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"

DATASET_PATHS = {
    "Corel-1K": DATASETS_DIR / "Corel-1K",
    "Corel-5K": DATASETS_DIR / "Corel-5K",
    "Corel-10K": DATASETS_DIR / "Corel-10K",
    "CIFAR-100": DATASETS_DIR / "CIFAR-100-PNG" / "test",
    "Fashion-MNIST": DATASETS_DIR / "Fashion-MNIST-PNG" / "test",
    "Paris": DATASETS_DIR / "Paris",
}

FEATURES_DIR = BASE_DIR / "features"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
TOP_K = 10
