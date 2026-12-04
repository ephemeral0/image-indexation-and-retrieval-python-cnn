
import pickle
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"


# =====================================
# 1. CONVERT CIFAR-100 TEST
# =====================================

def convert_cifar():

    source = DATASETS_DIR / "Cifar"
    destination = DATASETS_DIR / "CIFAR-100-PNG" / "test"

    with open(source / "meta", "rb") as f:
        meta = pickle.load(f, encoding="bytes")

    class_names = [
        name.decode("utf-8") if isinstance(name, bytes) else name
        for name in meta[b"fine_label_names"]
    ]

    with open(source / "test", "rb") as f:
        data = pickle.load(f, encoding="bytes")

    images = data[b"data"].reshape(-1, 3, 32, 32)
    images = images.transpose(0, 2, 3, 1)
    labels = data[b"fine_labels"]

    for i, (array, label) in enumerate(zip(images, labels)):

        class_name = class_names[int(label)]
        output_folder = destination / class_name
        output_folder.mkdir(parents=True, exist_ok=True)

        Image.fromarray(array).save(
            output_folder / f"{i:06d}.png"
        )

    print(f"CIFAR-100: {len(images)} test images converted!")


# =====================================
# 2. CONVERT FASHION-MNIST TEST
# =====================================

def convert_fashion():

    source = DATASETS_DIR / "Fashion-MNIST"
    destination = DATASETS_DIR / "Fashion-MNIST-PNG" / "test"

    classes = {
        0: "T-shirt_top",
        1: "Trouser",
        2: "Pullover",
        3: "Dress",
        4: "Coat",
        5: "Sandal",
        6: "Shirt",
        7: "Sneaker",
        8: "Bag",
        9: "Ankle_boot"
    }

    df = pd.read_csv(source / "fashion-mnist_test.csv")

    labels = df["label"].to_numpy()
    pixels = df.drop(columns=["label"]).to_numpy(dtype=np.uint8)
    images = pixels.reshape(-1, 28, 28)

    for i, (array, label) in enumerate(zip(images, labels)):

        class_name = classes[int(label)]
        output_folder = destination / class_name
        output_folder.mkdir(parents=True, exist_ok=True)

        Image.fromarray(array).save(
            output_folder / f"{i:06d}.png"
        )

    print(f"Fashion-MNIST: {len(images)} test images converted!")


# =====================================
# MAIN MENU
# =====================================

if __name__ == "__main__":

    print("\nChoose a dataset to convert:")
    print("1. CIFAR-100 (Test)")
    print("2. Fashion-MNIST (Test)")
    
    choice = input("\nYour choice: ").strip()

    if choice == "1":
        convert_cifar()

    elif choice == "2":
        convert_fashion()

    else:
        print("Invalid choice.")

    print("\nConversion finished.")
