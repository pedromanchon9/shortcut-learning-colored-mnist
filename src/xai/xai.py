import os

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


class GradCAM:
    """Calculates Grad-CAM heat maps, which show the areas of an image that a layer of the model
    uses for its prediction."""

    def __init__(self, model, target_layer):
        """Stores the model and starts listening to the chosen layer."""
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.hook = target_layer.register_forward_hook(
            self.save_activations
        )

    def save_activations(self, module, inputs, output):
        """Keeps the output of the layer when an image goes through the model, and asks for its
        gradients too."""
        self.activations = output
        output.register_hook(self.save_gradients)

    def save_gradients(self, gradient):
        """Keeps the gradients that reach the layer when going backwards through the model."""
        self.gradients = gradient

    def generate(self, image, target_class=None):
        """Returns the heat map of one image, with values between 0 and 1, and the digit it
        explains, which is the predicted one if none is given."""
        device = next(self.model.parameters()).device

        image = image.to(device)

        if image.dim() == 3:
            image = image.unsqueeze(0)

        if image.shape[0] != 1:
            raise ValueError(
                "Grad-CAM currently supports one image at a time."
            )

        self.model.eval()
        self.model.zero_grad()

        logits = self.model(image)

        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        score = logits[0, target_class]
        score.backward()

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * self.activations).sum(
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=image.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.detach().cpu(), target_class

    def remove_hooks(self):
        """Stops listening to the layer."""
        self.hook.remove()


def generate_gradcam(model, image, target_class=None):
    """Returns the Grad-CAM heat map of an image using the last convolutional layer of SmallCNN, and
    the digit it explains."""
    target_layer = model.features[3]

    gradcam = GradCAM(model, target_layer)

    try:
        heatmap, predicted_class = gradcam.generate(
            image,
            target_class
        )
    finally:
        gradcam.remove_hooks()

    return heatmap, predicted_class


def visualize_gradcam(
    image,
    heatmap,
    predicted_class=None,
    save_path=None
):
    """Draws the image next to its Grad-CAM heat map, and saves the figure or shows it on screen."""
    if image.dim() == 4:
        image = image[0]

    image = image.detach().cpu()

    original = image.permute(1, 2, 0).numpy()

    heatmap = torch.as_tensor(heatmap).detach().cpu()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(original)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(original)
    axes[1].imshow(
        heatmap.numpy(),
        cmap="jet",
        alpha=0.5
    )

    title = "Grad-CAM"

    if predicted_class is not None:
        title += f" - Class {predicted_class}"

    axes[1].set_title(title)
    axes[1].axis("off")

    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved: {save_path}")
        plt.close(fig)
    else:
        plt.show()


def integrated_gradients(
    model,
    image,
    target_class=None,
    baseline=None,
    steps=50
):
    """Measures how much each pixel influences the prediction by going in small steps from a
    baseline image (black by default) to the real one and averaging the gradients."""
    device = next(model.parameters()).device

    image = image.detach().to(device)

    if image.dim() == 4:
        image = image.squeeze(0)

    if image.dim() != 3:
        raise ValueError("Expected image shape (C, H, W).")

    image = image.unsqueeze(0)

    if baseline is None:
        baseline = torch.zeros_like(image)
    else:
        baseline = baseline.detach().to(device)

        if baseline.dim() == 3:
            baseline = baseline.unsqueeze(0)

        if baseline.shape != image.shape:
            raise ValueError(
                "Baseline and image must have the same shape."
            )

    model.eval()

    with torch.no_grad():
        logits = model(image)

        if target_class is None:
            target_class = logits.argmax(dim=1).item()

    difference = image - baseline

    total_gradients = torch.zeros_like(image)

    for step in range(steps + 1):

        alpha = step / steps

        interpolated = (
            baseline + alpha * difference
        ).detach().requires_grad_(True)

        model.zero_grad(set_to_none=True)

        output = model(interpolated)

        score = output[0, target_class]

        gradients = torch.autograd.grad(
            outputs=score,
            inputs=interpolated
        )[0]
        if step == 0 or step == steps:
            total_gradients += 0.5 * gradients
        else:
            total_gradients += gradients

    average_gradients = total_gradients / steps

    attributions = difference * average_gradients

    return attributions.squeeze(0).detach().cpu(), target_class


def visualize_integrated_gradients(
    image,
    attributions,
    target_class=None,
    save_path=None
):
    """Draws the image, the total influence of each pixel and its influence in each colour channel,
    and saves the figure or shows it on screen."""
    if image.dim() == 4:
        image = image[0]

    image = image.detach().cpu()
    attributions = attributions.detach().cpu()

    original = image.permute(1, 2, 0).numpy()

    total_attribution = (
        attributions.abs().sum(dim=0).numpy()
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 8)
    )

    for ax in axes.flat:
        ax.axis("off")

    axes[0, 0].imshow(original)
    axes[0, 0].set_title("Original Image")

    axes[0, 1].imshow(
        total_attribution,
        cmap="hot"
    )
    axes[0, 1].set_title("Overall Attribution")

    channel_names = ["Red", "Green", "Blue"]

    for i, name in enumerate(channel_names):

        attribution_map = attributions[i].numpy()

        max_abs = max(
            abs(attribution_map.min()),
            abs(attribution_map.max()),
            1e-8
        )

        ax = (
            axes[0, 2]
            if i == 0
            else axes[1, i - 1]
        )

        im = ax.imshow(
            attribution_map,
            cmap="seismic",
            vmin=-max_abs,
            vmax=max_abs
        )

        ax.set_title(f"{name} Channel Attribution")

        fig.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

    if target_class is not None:
        fig.suptitle(
            f"Integrated Gradients - Class {target_class}"
        )

    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved: {save_path}")
        plt.close(fig)
    else:
        plt.show()
