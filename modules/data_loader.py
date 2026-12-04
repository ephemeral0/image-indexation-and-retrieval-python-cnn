
from pathlib import Path

from modules.config import DATASET_PATHS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_dataset(dataset_name):

    if dataset_name not in DATASET_PATHS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    root = DATASET_PATHS[dataset_name]

    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    image_paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise ValueError(f"No images found in {root}")

    image_ids = []
    labels = []

    for path in image_paths:
        image_ids.append(str(path.relative_to(root)))
        labels.append(path.parent.name if path.parent != root else "Not available")

    print(f"{dataset_name}: {len(image_paths)} images loaded.")

    return image_paths, image_ids, labels


def load_corel_all():

    all_paths = []
    all_ids = []
    all_labels = []

    for dataset_name in ["Corel-1K", "Corel-5K", "Corel-10K"]:

        paths, ids, labels = load_dataset(dataset_name)

        all_paths.extend(paths)
        all_ids.extend([f"{dataset_name}/{image_id}" for image_id in ids])
        all_labels.extend(labels)

    print(f"\nCombined Corel dataset: {len(all_paths)} images.")

    return all_paths, all_ids, all_labels
