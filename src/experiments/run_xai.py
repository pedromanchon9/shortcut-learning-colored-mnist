import os

import torch

from src.datasets.data_mitigations import get_mitigated_loaders
from src.training.models import build_model
from src.xai.lime_xai import (
    get_explanation,
    visualize_explanation_lime,
    visualize_heatmap_lime,
)
from src.xai.xai import (
    generate_gradcam,
    integrated_gradients,
    visualize_gradcam,
    visualize_integrated_gradients,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

P = 0.99
SEED = 0
OUTPUT_DIR = "results/xai"


def load_model(checkpoint_path, loaders):
    """Creates a CNN and loads its trained weights from a file."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    images, _, _ = next(iter(loaders["train_biased"]))
    model = build_model("cnn", images).to(DEVICE)

    model.load_state_dict(checkpoint)
    model.eval()

    print(f"Loaded: {checkpoint_path}")

    return model


def main():
    """Finds a digit where the colour fools the baseline but not every mitigated model, and saves
    its Grad-CAM, Integrated Gradients and LIME figures for the four models."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Preparing data loaders...")

    loaders = get_mitigated_loaders(
        mitigation="none",
        batch_size=128,
        p=P,
        seed=SEED,
        n_train=None,
    )

    print("Loading trained models...")

    models = {
        "Baseline": load_model(
            "checkpoints/none_p099_seed0.pth",
            loaders,
        ),
        "Augmentation": load_model(
            "checkpoints/augmentation_p099_seed0.pth",
            loaders,
        ),
        "Rebalancing": load_model(
            "checkpoints/rebalancing_p099_seed0.pth",
            loaders,
        ),
        "Reweighting": load_model(
            "checkpoints/reweighting_p099_seed0.pth",
            loaders,
        ),
    }

    test_loader = loaders["test_conflicting"]

    print("\nSearching for an informative example...")

    selected_image = None
    selected_label = None
    selected_color = None

    for images, labels, shortcut_labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        shortcut_labels = shortcut_labels.to(DEVICE)

        with torch.no_grad():
            predictions = {
                name: model(images).argmax(dim=1)
                for name, model in models.items()
            }

        baseline_preds = predictions["Baseline"]

        mitigation_correct = (
            (predictions["Augmentation"] == labels)
            | (predictions["Rebalancing"] == labels)
            | (predictions["Reweighting"] == labels)
        )

        mask = (
            (baseline_preds == shortcut_labels)
            & (baseline_preds != labels)
            & mitigation_correct
        )

        indices = torch.where(mask)[0]

        if len(indices) > 0:
            idx = indices[0].item()

            selected_image = images[idx:idx + 1]
            selected_label = labels[idx].item()
            selected_color = shortcut_labels[idx].item()

            print("Informative example found!")
            print(f"True digit: {selected_label}")
            print(f"Shortcut colour label: {selected_color}")

            for name, preds in predictions.items():
                print(f"{name} prediction: {preds[idx].item()}")

            break

    if selected_image is None:
        print("No ideal example found. Using the first test image.")

        images, labels, shortcut_labels = next(iter(test_loader))

        selected_image = images[0:1].to(DEVICE)
        selected_label = labels[0].item()
        selected_color = shortcut_labels[0].item()

        print(f"True digit: {selected_label}")
        print(f"Shortcut colour label: {selected_color}")

    for name, model in models.items():

        print(f"\nGenerating XAI for {name}...")

        heatmap, prediction = generate_gradcam(
            model,
            selected_image,
        )

        visualize_gradcam(
            selected_image,
            heatmap,
            prediction,
            save_path=f"{OUTPUT_DIR}/{name.lower()}_gradcam.png",
        )

        attribution, prediction = integrated_gradients(
            model,
            selected_image,
            steps=50,
        )

        visualize_integrated_gradients(
            selected_image,
            attribution,
            prediction,
            save_path=f"{OUTPUT_DIR}/{name.lower()}_integrated_gradients.png",
        )

        explanation = get_explanation(
            image=selected_image.squeeze(0),
            model=model,
            device=DEVICE,
            num_samples=1000,
        )

        visualize_explanation_lime(
            explanation=explanation,
            model_name=name,
            true_label=selected_label,
            save_path=f"{OUTPUT_DIR}/{name.lower()}_lime.png",
        )

        visualize_heatmap_lime(
            explanation=explanation,
            model_name=name,
            true_label=selected_label,
            save_path=f"{OUTPUT_DIR}/{name.lower()}_lime_heatmap.png",
        )

        print(f"{name}: prediction = {prediction}")

    print("\nXAI generation completed!")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
