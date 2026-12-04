
import numpy as np
import torch

from PIL import Image
from torchvision import transforms

from modules.config import FEATURES_DIR, DATASET_PATHS


preprocessing = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


FEATURE_DIMENSIONS = {
    "ResNet-18": 512,
    "ResNet-50": 2048,
    "VGG-16": 512,
    "SqueezeNet": 512
}


def extract_features(image, model):
    image = image.convert("RGB")
    tensor = preprocessing(image).unsqueeze(0)

    with torch.no_grad():
        features = model(tensor)

    return features.flatten().numpy().astype(np.float32)


def extract_image_from_path(image_path, model):
    with Image.open(image_path) as image:
        return extract_features(image, model)


def get_cache_path(dataset_name, network_name, image_count):
    return FEATURES_DIR / (
        f"{dataset_name}_{network_name}_{image_count}_features.npy"
    )


def find_existing_cache(dataset_name, network_name, image_count):

    candidates = [
        FEATURES_DIR / f"{dataset_name}_{network_name}_{image_count}_features.npy",
        FEATURES_DIR / f"{dataset_name}_test_{network_name}_{image_count}_features.npy"
    ]

    expected_dimension = FEATURE_DIMENSIONS[network_name]

    for cache_path in candidates:
        if cache_path.exists():
            features = np.load(cache_path, mmap_mode="r")

            # Accept partial caches when some images were unreadable
            if (
                features.ndim == 2
                and features.shape[0] <= image_count
                and features.shape[0] > 0
                and features.shape[1] == expected_dimension
            ):
                return cache_path

    return None


def load_or_extract_subset(
    dataset_name,
    image_paths,
    image_ids,
    labels,
    network_name,
    model,
    cache_path
):

    expected_dimension = FEATURE_DIMENSIONS[network_name]

    # First identify readable images and keep their metadata aligned
    valid_paths = []
    valid_ids = []
    valid_labels = []

    print(f"\nChecking images in {dataset_name}...")

    for i, image_path in enumerate(image_paths):

        try:
            with Image.open(image_path) as image:
                image.verify()

            valid_paths.append(image_path)
            valid_ids.append(image_ids[i])
            valid_labels.append(labels[i])

        except Exception as error:
            print(f"Skipping unreadable image: {image_path.name}")
            print(f"Reason: {error}")

    valid_count = len(valid_paths)

    print(f"Valid images: {valid_count}/{len(image_paths)}")

    # Reuse cache if its number of rows matches the readable images
    if cache_path.exists():

        print(f"\nChecking existing features: {cache_path.name}")

        features = np.load(cache_path)

        if features.shape == (valid_count, expected_dimension):
            print("Compatible features found. Reusing them!")

            return features, valid_paths, valid_ids, valid_labels

        print("Cache incompatible. Extracting valid images again.")

    else:
        print(f"\nNo compatible cache found: {cache_path.name}")

    # Extract only readable images
    extracted = []

    for i, image_path in enumerate(valid_paths):

        with Image.open(image_path) as image:
            vector = extract_features(image, model)

        extracted.append(vector)

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{valid_count} images")

    features = np.asarray(extracted, dtype=np.float32)

    np.save(cache_path, features)

    print(f"\nFeatures saved: {cache_path.name}")
    print(f"Extracted features: {len(features)}")

    return features, valid_paths, valid_ids, valid_labels

def load_or_extract_features(
    dataset_key,
    image_paths,
    image_ids,
    labels,
    network_name,
    model
):

    if dataset_key == "Corel-All":

        all_features = []
        all_paths = []
        all_ids = []
        all_labels = []

        for dataset_name in ["Corel-1K", "Corel-5K", "Corel-10K"]:

            root = DATASET_PATHS[dataset_name]

            indices = [
                i for i, path in enumerate(image_paths)
                if path.is_relative_to(root)
            ]

            subset_paths = [image_paths[i] for i in indices]
            subset_ids = [image_ids[i] for i in indices]
            subset_labels = [labels[i] for i in indices]

            cache_path = find_existing_cache(
                dataset_name,
                network_name,
                len(subset_paths)
            )

            if cache_path is None:
                cache_path = get_cache_path(
                    dataset_name,
                    network_name,
                    len(subset_paths)
                )

            features, valid_paths, valid_ids, valid_labels = (
                load_or_extract_subset(
                    dataset_name,
                    subset_paths,
                    subset_ids,
                    subset_labels,
                    network_name,
                    model,
                    cache_path
                )
            )

            all_features.append(features)
            all_paths.extend(valid_paths)
            all_ids.extend(valid_ids)
            all_labels.extend(valid_labels)

        features = np.concatenate(all_features, axis=0)

        return features, all_paths, all_ids, all_labels

    image_count = len(image_paths)

    cache_path = find_existing_cache(
        dataset_key,
        network_name,
        image_count
    )

    if cache_path is None:
        cache_path = get_cache_path(
            dataset_key,
            network_name,
            image_count
        )

    return load_or_extract_subset(
        dataset_key,
        image_paths,
        image_ids,
        labels,
        network_name,
        model,
        cache_path
    )
