
import matplotlib.pyplot as plt

from PIL import Image


def display_results(
    query_path,
    result_paths,
    result_ids,
    result_labels,
    scores,
    top_indices,
    query_label,
    relevant_flags,
    precision,
    recall
):

    fig, axes = plt.subplots(3, 4, figsize=(17, 11))
    axes = axes.flatten()

    # Query image
    with Image.open(query_path) as image:
        axes[0].imshow(image.convert("RGB"))

    axes[0].set_title(
        f"QUERY IMAGE\nClass: {query_label or 'Unknown'}",
        fontweight="bold"
    )
    axes[0].axis("off")

    # Display retrieved images
    for rank, index in enumerate(top_indices):

        ax = axes[rank + 1]

        with Image.open(result_paths[index]) as image:
            ax.imshow(image.convert("RGB"))

        if relevant_flags is None:
            status = "RELEVANCE UNKNOWN"
        elif relevant_flags[rank]:
            status = "CORRECT"
        else:
            status = "INCORRECT"

        ax.set_title(
            f"Rank {rank + 1}\n"
            f"{result_ids[index]}\n"
            f"Class: {result_labels[index]}\n"
            f"Similarity: {scores[index] * 100:.2f}%\n"
            f"{status}",
            fontsize=8
        )

        ax.axis("off")

    # Hide unused image placeholders
    for i in range(len(top_indices) + 1, len(axes)):
        axes[i].axis("off")

    # Display evaluation metrics
    if precision is not None:

        fig.suptitle(
            f"Precision@10: {precision * 100:.2f}%"
            f"     |     Recall@10: {recall * 100:.2f}%",
            fontsize=14,
            fontweight="bold"
        )

    else:
        fig.suptitle(
            "Precision@10: N/A     |     Recall@10: N/A"
            " (Query class unknown)",
            fontsize=12
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()
