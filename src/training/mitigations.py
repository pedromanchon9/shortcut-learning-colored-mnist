import torch
import torch.nn.functional as F


def batch_weights(labels: torch.Tensor, shortcut_labels: torch.Tensor,
                  upweight: float = 10.0) -> torch.Tensor:
    """Gives a bigger weight to the images whose colour doesn't match their label, and a weight of 1
    to the rest."""
    weights = torch.ones(len(labels), device=labels.device)
    weights[shortcut_labels != labels] = upweight
    return weights


def weighted_cross_entropy(logits: torch.Tensor, labels: torch.Tensor,
                           weights: torch.Tensor) -> torch.Tensor:
    """Calculates the error of each image, multiplies it by its weight and returns the average."""
    per_sample = F.cross_entropy(logits, labels, reduction="none")
    return (per_sample * weights).mean()


def reweighting_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    shortcut_labels: torch.Tensor,
    upweight: float = 10.0
) -> torch.Tensor:
    """Calculates the training error so that the images whose colour doesn't match their label count
    more."""
    weights = batch_weights(
        labels,
        shortcut_labels,
        upweight
    )

    return weighted_cross_entropy(logits, labels, weights)
