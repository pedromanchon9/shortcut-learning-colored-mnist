import os

import torch
from torch.utils.data import Dataset, TensorDataset

from src.datasets.data import get_datasets, make_loaders
from src.datasets.shortcuts import colorize

MITIGATIONS = ("none", "augmentation", "rebalancing")


class RandomColorDataset(Dataset):
    """Training set for the augmentation method, where each digit gets a new random colour every
    time it is read."""

    def __init__(self, gray_images, labels, seed=0):
        """Stores the grey digits and their labels, and prepares the random colours so that they can
        be repeated with the same seed."""
        self.gray_images = gray_images
        self.labels = labels
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        """Returns the number of digits in the dataset."""
        return len(self.labels)

    def __getitem__(self, i):
        """Returns digit number i painted with a new random colour, its label and the number of that
        colour."""
        color_id = torch.randint(0, 10, (1,), generator=self.generator)
        image = colorize(self.gray_images[i].unsqueeze(0), color_id)[0]
        return image, self.labels[i], color_id[0]


def add_conflicting(biased, gray_images, p_target=0.5, seed=0):
    """Adds copies of training digits painted with a wrong colour until the colour matches the label
    only in a share p_target of the images."""
    images, labels, color_ids = biased.tensors
    n = len(labels)
    n_match = (color_ids == labels).sum().item()

    k = round(n_match / p_target) - n
    if k <= 0:
        raise ValueError(f"p_target={p_target} is not below the current correlation "
                         f"{n_match / n:.3f}: nothing to add")

    generator = torch.Generator().manual_seed(seed)

    order = torch.randperm(n, generator=generator)
    idx = order[torch.arange(k) % n]

    shift = torch.randint(1, 10, (k,), generator=generator)
    wrong_ids = (labels[idx] + shift) % 10

    new_images = colorize(gray_images[idx], wrong_ids)
    return TensorDataset(
        torch.cat([images, new_images]),
        torch.cat([labels, labels[idx]]),
        torch.cat([color_ids, wrong_ids]),
    )


def get_mitigated_loaders(mitigation="none", batch_size=128, p=0.9, seed=0,
                          root="data", n_train=None, p_target=0.5):
    """Returns the usual data loaders, but with the biased training set changed by the chosen method
    (none, augmentation or rebalancing)."""
    if mitigation not in MITIGATIONS:
        raise ValueError(f"mitigation must be one of {MITIGATIONS}, got {mitigation!r}")

    datasets = get_datasets(p, seed, root, n_train)

    clean_images, clean_labels, _ = datasets["train_clean"].tensors
    gray_images = clean_images[:, 0]

    if mitigation == "augmentation":
        datasets["train_biased"] = RandomColorDataset(gray_images, clean_labels, seed)
    elif mitigation == "rebalancing":
        datasets["train_biased"] = add_conflicting(datasets["train_biased"], gray_images,
                                                   p_target, seed)

    return make_loaders(datasets, batch_size, seed)


def colour_label_match(loader):
    """Returns the share of images whose colour is the one of their class."""
    match = total = 0
    for _, labels, shortcut_labels in loader:
        match += (shortcut_labels == labels).sum().item()
        total += len(labels)
    return match / total


def save_examples(path="results/figures/mitigation_examples.png", p=0.9, p_target=0.5):
    """Saves a figure with training digits from the baseline, from two epochs of augmentation and
    from the copies added by rebalancing."""
    import matplotlib.pyplot as plt

    datasets = get_datasets(p=p, n_train=1000)
    gray_images = datasets["train_clean"].tensors[0][:, 0]
    labels = datasets["train_clean"].tensors[1]
    augmented = RandomColorDataset(gray_images, labels)
    rebalanced = add_conflicting(datasets["train_biased"], gray_images, p_target)

    n = 10
    rows = {
        "train_biased": [datasets["train_biased"][i] for i in range(n)],
        "augmentation, epoch 1": [augmented[i] for i in range(n)],
        "augmentation, epoch 2": [augmented[i] for i in range(n)],
        "rebalancing, added copies": [rebalanced[len(labels) + i] for i in range(n)],
    }

    fig, axes = plt.subplots(len(rows), n, figsize=(n * 1.1, len(rows) * 1.4))
    for r, (title, samples) in enumerate(rows.items()):
        for c, (image, label, color_id) in enumerate(samples):
            ax = axes[r, c]
            ax.imshow(image.permute(1, 2, 0).numpy())
            ax.set_title(f"y={label.item()} c={color_id.item()}", fontsize=7)
            ax.axis("off")
        axes[r, 0].text(-0.3, 0.5, title, transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved {path}")


if __name__ == "__main__":
    from src.training.evaluate import evaluate_all, results_table
    from src.training.models import build_model
    from src.training.train import set_seed, train

    P, P_TARGET, N_TRAIN = 0.9, 0.5, 5000

    all_loaders = {}
    for mitigation in MITIGATIONS:
        loaders = get_mitigated_loaders(mitigation, p=P, n_train=N_TRAIN, p_target=P_TARGET)
        all_loaders[mitigation] = loaders
        train_loader = loaders["train_biased"]
        print(f"{mitigation:12s} train images {len(train_loader.dataset):6d}  "
              f"colour == label: {colour_label_match(train_loader):.3f}")

    save_examples(p=P, p_target=P_TARGET)

    runs = {}
    for mitigation, loaders in all_loaders.items():
        print(f"--- training {mitigation}")
        set_seed(42)
        images, _, _ = next(iter(loaders["train_biased"]))
        model = build_model("cnn", images)
        train(model, loaders["train_biased"], epochs=3)
        runs[("cnn", mitigation)] = model

    print()
    print(results_table(evaluate_all(runs, all_loaders["none"])))
