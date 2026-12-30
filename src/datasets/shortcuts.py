import torch
from torch.utils.data import TensorDataset
from torchvision import datasets

MODES = ("correlated", "random", "inverted")

COLORS = torch.tensor(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.0],
        [0.5, 0.5, 0.5],
    ],
    dtype=torch.float32,
)


def check_arguments(p, mode):
    """Stops with a clear error if p is not between 0 and 1 or if the mode doesn't exist."""
    if not 0 <= p <= 1:
        raise ValueError(f"p must be in [0, 1], got {p}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def choose_color_ids(labels, p, mode, generator):
    """Chooses the colour number (0-9) of each image: its class colour with probability p and a
    random one otherwise (correlated), always random (random), or the colour of the next digit
    (inverted)."""
    check_arguments(p, mode)
    n = len(labels)

    if mode == "inverted":
        return (labels + 1) % 10

    random_ids = torch.randint(0, 10, (n,), generator=generator)

    if mode == "random":
        return random_ids

    keep = torch.rand(n, generator=generator) < p

    return torch.where(keep, labels, random_ids)


def colorize(images, color_ids):
    """Paints grey digits with their chosen colours, turning one channel into three (RGB) and
    keeping the background black."""
    colors = COLORS[color_ids].view(-1, 3, 1, 1)

    return images.unsqueeze(1) * colors


def make_colored_mnist(train, p=0.9, mode="correlated", root="data", seed=0):
    """Loads MNIST and returns the digits painted with the chosen colouring rule together with their
    labels, always the same for the same seed."""
    check_arguments(p, mode)

    generator = torch.Generator().manual_seed(seed)

    mnist = datasets.MNIST(root=root, train=train, download=True)

    images = mnist.data.float() / 255.0
    labels = mnist.targets

    color_ids = choose_color_ids(labels, p, mode, generator)
    x = colorize(images, color_ids)
    return TensorDataset(x, labels)


if __name__ == "__main__":
    p = 0.9
    x, y = make_colored_mnist(train=True, p=p).tensors

    print(f"x: shape {tuple(x.shape)}, dtype {x.dtype}")
    print(f"x: min {x.min().item():.3f}, max {x.max().item():.3f}")
    print(f"y: shape {tuple(y.shape)}, dtype {y.dtype}")
    print(f"y: min {y.min().item()}, max {y.max().item()}")

    brightest = x.amax(dim=(2, 3))
    color_ids = torch.cdist(brightest, COLORS).argmin(dim=1)
    match = (color_ids == y).float().mean().item()
    print(f"colour matches label: {match:.4f} (expected about {p + (1 - p) / 10:.4f})")

    x2, y2 = make_colored_mnist(train=True, p=p).tensors
    same = torch.equal(x, x2) and torch.equal(y, y2)
    print(f"same seed gives identical data: {same}")
