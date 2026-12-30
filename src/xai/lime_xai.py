import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from lime import lime_image
from skimage.segmentation import mark_boundaries


def make_predict_fn(model: torch.nn.Module, device: torch.device):
    """Creates the prediction function that LIME needs to ask the model about many changed versions
    of an image."""
    model.eval()

    def predict_fn(batch: np.ndarray) -> np.ndarray:
        """Takes a batch of images and returns the probability of each digit for each one."""
        tensor = (
            torch.from_numpy(batch)
            .float()
            .permute(0, 3, 1, 2)
            .to(device)
        )

        with torch.no_grad():
            probabilities = F.softmax(model(tensor), dim=1)

        return probabilities.cpu().numpy()

    return predict_fn


def get_explanation(
    image: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device,
    top_labels: int = 5,
    hide_color: int = 0,
    num_samples: int = 1000,
):
    """Uses LIME to find which regions of an image influence the model's prediction, by hiding
    regions in num_samples random ways."""
    image_np = (
        image.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
        .astype("double")
    )

    predict_fn = make_predict_fn(model, device)

    explainer = lime_image.LimeImageExplainer()

    explanation = explainer.explain_instance(
        image_np,
        predict_fn,
        top_labels=top_labels,
        hide_color=hide_color,
        num_samples=num_samples,
    )

    return explanation


def visualize_explanation_lime(
    explanation,
    model_name: str,
    true_label: int,
    save_path: str | None = None,
):
    """Draws the borders of the most important regions on the image, and saves the figure or shows
    it on screen."""
    top_label = explanation.top_labels[0]

    _, mask = explanation.get_image_and_mask(
        top_label, positive_only=False, num_features=8, hide_rest=False
    )

    print("segments:", np.unique(explanation.segments).size, "| marked pixels:", mask.sum())

    original = np.clip(explanation.image, 0, 1)

    scale = 10
    up = lambda a: np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)

    fig = plt.figure(figsize=(5, 5))
    plt.imshow(
        mark_boundaries(up(original), up(mask), color=(1, 1, 0), mode="thick"),
        interpolation="nearest",
    )
    plt.title(
        f"{model_name.capitalize()} - "
        f"predicted: {top_label}, true: {true_label}"
    )
    plt.axis("off")

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {save_path}")
    else:
        plt.show()


def visualize_heatmap_lime(
    explanation,
    model_name: str,
    true_label: int,
    save_path: str | None = None,
    label: int | None = None,
):
    """Draws the regions that support a digit in red and those against it in blue, and saves the
    figure or shows it on screen."""
    label = explanation.top_labels[0] if label is None else label

    weights = dict(explanation.local_exp[label])
    lookup = np.zeros(explanation.segments.max() + 1)
    for seg_id, w in weights.items():
        lookup[seg_id] = w
    heatmap = lookup[explanation.segments]

    m = np.abs(heatmap).max() + 1e-8

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(np.clip(explanation.image, 0, 1), interpolation="nearest")
    axes[0].set_title("image")
    im = axes[1].imshow(heatmap, cmap="RdBu_r", vmin=-m, vmax=m, interpolation="nearest")
    axes[1].set_title(f"LIME heat map, class {label}")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.suptitle(f"{model_name.capitalize()} - true: {true_label}")

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {save_path}")
    else:
        plt.show()
