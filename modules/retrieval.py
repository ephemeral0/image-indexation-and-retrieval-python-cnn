
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def search_similar_images(
    query_features,
    image_paths,
    features,
    labels,
    query_label,
    query_path=None,
    top_k=10
):

    scores = cosine_similarity(
        query_features.reshape(1, -1),
        features
    )[0]

    # Exclude the query itself if it belongs to the dataset
    query_is_in_dataset = False

    if query_path is not None:
        query_path = query_path.resolve()

        for i, path in enumerate(image_paths):
            if path.resolve() == query_path:
                scores[i] = -np.inf
                query_is_in_dataset = True
                break

    # Get the top results
    valid_indices = np.where(np.isfinite(scores))[0]
    top_indices = valid_indices[
        np.argsort(scores[valid_indices])[::-1][:top_k]
    ]

    # Evaluate only when the query class is known
    if query_label is not None and query_label != "Not available":

        relevant_flags = [
            labels[index] == query_label
            for index in top_indices
        ]

        relevant_returned = sum(relevant_flags)

        total_relevant = sum(
            label == query_label for label in labels
        )

        if query_is_in_dataset:
            total_relevant -= 1

        precision = (
            relevant_returned / len(top_indices)
            if len(top_indices) > 0 else 0
        )

        recall = (
            relevant_returned / total_relevant
            if total_relevant > 0 else 0
        )

    else:
        relevant_flags = None
        precision = None
        recall = None

    return top_indices, scores, relevant_flags, precision, recall
