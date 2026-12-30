import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.datasets.data import get_datasets

P = 0.9
FIGURE = "results/figures/data_examples.png"
N_EXAMPLES = 10

SETS = ("train_biased", "test_aligned", "test_random", "test_conflicting", "test_clean")


def colour_matches_label(dataset):
    """Returns the share of images whose colour is the one of their class."""
    _, labels, colour_ids = dataset.tensors
    return (colour_ids == labels).float().mean().item()


def check(condition, message):
    """Prints whether a check passed and stops the script if it failed."""
    print(f"  [{'ok' if condition else 'FAILED'}] {message}")
    if not condition:
        raise SystemExit(f"data check failed: {message}")


def run_checks(datasets):
    """Checks that every dataset has the right image shape, pixel values and share of matching
    colours."""
    for name in SETS:
        images, labels, _ = datasets[name].tensors
        match = colour_matches_label(datasets[name])
        print(f"{name}: {len(labels)} images, colour == label for {match:.3f}")

        check(images.dim() == 4 and tuple(images.shape[1:]) == (3, 28, 28),
              f"shape is (N, 3, 28, 28), got {tuple(images.shape)}")
        check(images.min() >= 0 and images.max() <= 1, "pixel values are in [0, 1]")

        if name == "train_biased":
            expected = P + (1 - P) / 10
            check(abs(match - expected) < 0.01, f"about {expected:.2f} (p = {P})")
        elif name == "test_aligned":
            check(match == 1.0, "every digit has the colour of its class")
        elif name == "test_random":
            check(abs(match - 0.1) < 0.02, "about 0.10 (colour chosen at random)")
        elif name == "test_conflicting":
            check(match == 0.0, "no digit has the colour of its class")
        elif name == "test_clean":
            check((images[:, 0] == images[:, 1]).all().item()
                  and (images[:, 1] == images[:, 2]).all().item(),
                  "white digits: the 3 colour channels are identical")


def save_examples(datasets, path=FIGURE):
    """Saves a figure with one row of example digits for each dataset."""
    fig, axes = plt.subplots(len(SETS), N_EXAMPLES, figsize=(N_EXAMPLES * 1.1, len(SETS) * 1.3))
    for row, name in enumerate(SETS):
        images, labels, _ = datasets[name].tensors
        for col in range(N_EXAMPLES):
            ax = axes[row, col]
            ax.imshow(images[col].permute(1, 2, 0).numpy())
            ax.set_title(f"label {labels[col].item()}", fontsize=7)
            ax.axis("off")
        axes[row, 0].text(-0.3, 0.5, name, transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def main():
    """Builds the datasets, checks them and saves the example figure."""
    datasets = get_datasets(p=P)
    run_checks(datasets)
    save_examples(datasets)
    print("all data checks passed")


if __name__ == "__main__":
    main()
