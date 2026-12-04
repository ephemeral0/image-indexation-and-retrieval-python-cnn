from tkinter import Tk, filedialog
from pathlib import Path

from modules.data_loader import load_dataset, load_corel_all
from modules.networks import load_network
from modules.feature_extraction import (
    load_or_extract_features,
    extract_image_from_path
)
from modules.retrieval import search_similar_images
from modules.visualization import display_results
from modules.config import TOP_K

def choose_query_image():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    image_path = filedialog.askopenfilename(
        title="Choose a query image",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp"),
            ("All files", "*.*")
        ]
    )

    root.destroy()

    return Path(image_path) if image_path else None


def detect_query_label(query_path, image_paths, labels):

    # 1. Check if the query image belongs to the dataset
    query_resolved = query_path.resolve()

    for i, path in enumerate(image_paths):
        if path.resolve() == query_resolved:
            label = labels[i]
            return None if label == "Not available" else label

    # 2. Search through all parent folders for a matching class
    known_labels = {
        str(label).strip().lower()
        for label in labels
        if label != "Not available"
    }

    for folder in query_path.parents:
        if folder.name.strip().lower() in known_labels:
            # Return the original label to preserve its exact spelling
            for label in labels:
                if str(label).strip().lower() == folder.name.strip().lower():
                    return label

    return None


def main():

    print("\n========== IMAGE RETRIEVAL SYSTEM ==========\n")

    # 1. Choose CNN
    print("Choose a CNN:")
    print("1. ResNet-18")
    print("2. ResNet-50")
    print("3. VGG-16")
    print("4. SqueezeNet")

    network_options = {
        "1": "ResNet-18",
        "2": "ResNet-50",
        "3": "VGG-16",
        "4": "SqueezeNet"
    }

    choice = input("\nYour choice: ").strip()

    if choice not in network_options:
        print("Invalid CNN choice.")
        return

    network_name = network_options[choice]

    # 2. Choose dataset
    print("\nChoose a dataset:")
    print("1. Corel (Corel-1K + Corel-5K + Corel-10K)")
    print("2. CIFAR-100 (Test)")
    print("3. Fashion-MNIST (Test)")
    print("4. Paris")

    dataset_options = {
        "1": "Corel",
        "2": "CIFAR-100",
        "3": "Fashion-MNIST",
        "4": "Paris"
    }

    choice = input("\nYour choice: ").strip()

    if choice not in dataset_options:
        print("Invalid dataset choice.")
        return

    dataset_name = dataset_options[choice]

    # 3. Load dataset
    if dataset_name == "Corel":
        image_paths, image_ids, labels = load_corel_all()
        cache_key = "Corel-All"
    else:
        image_paths, image_ids, labels = load_dataset(dataset_name)
        cache_key = dataset_name

    # 4. Load CNN and features once
    model = load_network(network_name)

    features, image_paths, image_ids, labels = load_or_extract_features(
    cache_key,
    image_paths,
    image_ids,
    labels,
    network_name,
    model
)

    print("\n========== READY FOR QUERIES ==========")

    # 5. Query loop
    while True:

        print("\nChoose an image from your computer.")
        query_path = choose_query_image()

        if query_path is None:
            print("No image selected.")

        else:
            try:
                query_features = extract_image_from_path(
                    query_path,
                    model
                )

                # Detect query class
                query_label = detect_query_label(
                    query_path,
                    image_paths,
                    labels
                )

                if query_label is None:
                    print(
                        "\nQuery class unknown. "
                        "Metrics cannot be calculated."
                    )
                else:
                    print(f"\nQuery class: {query_label}")

                # Search and evaluate
                (
                    top_indices,
                    scores,
                    relevant_flags,
                    precision,
                    recall
                ) = search_similar_images(
                    query_features,
                    image_paths,
                    features,
                    labels,
                    query_label,
                    query_path=query_path,
                    top_k=TOP_K
                )

                # Display results
                display_results(
                    query_path,
                    image_paths,
                    image_ids,
                    labels,
                    scores,
                    top_indices,
                    query_label,
                    relevant_flags,
                    precision,
                    recall
                )

            except Exception as error:
                print(f"\nError processing query: {error}")

        # 6. Continue or quit
        print("\n-----------------------------------")

        answer = input(
            "Press Enter for another query or Q to quit: "
        )

        if answer.strip().lower() == "q":
            print("\nExiting Image Retrieval System.")
            break


if __name__ == "__main__":
    main()
