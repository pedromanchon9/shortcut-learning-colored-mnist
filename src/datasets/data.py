import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from src.datasets.shortcuts import choose_color_ids, colorize


def load_mnist(train, root="data"):
    """Downloads MNIST if needed and returns its images, with values between 0 and 1, and their
    labels."""
    mnist = datasets.MNIST(root=root, train=train, download=True)
    return mnist.data.float() / 255.0, mnist.targets


def colored_dataset(images, labels, p, mode, seed):
    """Paints the digits with the given colouring rule and keeps the colour number of each one next
    to its label."""
    generator = torch.Generator().manual_seed(seed)
    color_ids = choose_color_ids(labels, p, mode, generator)
    return TensorDataset(colorize(images, color_ids), labels, color_ids)


def clean_dataset(images, labels):
    """Builds a dataset of white digits without any colour, marked with -1 to say that there is no
    shortcut."""
    x = images.unsqueeze(1).repeat(1, 3, 1, 1)
    no_shortcut = torch.full_like(labels, -1)
    return TensorDataset(x, labels, no_shortcut)


def get_datasets(p=0.9, seed=0, root="data", n_train=None):
    """Builds the two training sets and the four test sets, using only the first n_train training
    images if that number is given."""
    train_images, train_labels = load_mnist(train=True, root=root)
    test_images, test_labels = load_mnist(train=False, root=root)

    if n_train is not None:
        train_images, train_labels = train_images[:n_train], train_labels[:n_train]

    return {
        "train_clean":      clean_dataset(train_images, train_labels),
        "train_biased":     colored_dataset(train_images, train_labels, p, "correlated", seed),
        "test_clean":       clean_dataset(test_images, test_labels),
        "test_aligned":     colored_dataset(test_images, test_labels, 1.0, "correlated", seed + 1),
        "test_random":      colored_dataset(test_images, test_labels, p, "random", seed + 2),
        "test_conflicting": colored_dataset(test_images, test_labels, p, "inverted", seed + 3),
    }


def get_loaders(batch_size=128, p=0.9, seed=0, root="data", n_train=None):
    """Builds all the datasets and returns them ready to be read in batches."""
    return make_loaders(get_datasets(p, seed, root, n_train), batch_size, seed)


def make_loaders(datasets, batch_size=128, seed=0):
    """Prepares each dataset to be read in batches, shuffling only the training sets and always in
    the same order for the same seed."""
    loaders = {}
    for name, dataset in datasets.items():
        is_train = name.startswith("train")
        generator = torch.Generator().manual_seed(seed)
        loaders[name] = DataLoader(dataset, batch_size=batch_size, shuffle=is_train, generator=generator)
    return loaders


if __name__ == "__main__":
    p = 0.9
    loaders = get_loaders(p=p)

    for name, loader in loaders.items():
        images, labels, shortcut_labels = next(iter(loader))
        print(f"{name:17s} {tuple(images.shape)} {images.dtype} "
              f"labels {labels[:5].tolist()} shortcut {shortcut_labels[:5].tolist()}")

    for name, loader in loaders.items():
        _, labels, shortcut_labels = loader.dataset.tensors
        match = (shortcut_labels == labels).float().mean().item()
        print(f"{name:17s} colour == label: {match:.3f}")
