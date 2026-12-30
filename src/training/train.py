import os
import random

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed=42):
    """Fixes all the random numbers, so that the same training can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Returns the GPU if there is one, and the CPU if not."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cross_entropy_loss(scores, labels, shortcut_labels=None):
    """Calculates the normal training error, receiving the colour labels but ignoring them so that
    every loss can be called in the same way."""
    return F.cross_entropy(scores, labels)


def train(model, loader, epochs=5, lr=1e-3, loss_fn=None, device=None):
    """Trains the model for some epochs with the Adam optimizer Pand the chosen loss, and returns the
    average error of each epoch."""
    loss_fn = loss_fn or cross_entropy_loss
    device = device or get_device()
    model.to(device)
    print(f"Training on: {device}")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss, n = 0.0, 0
        for images, labels, shortcut_labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            shortcut_labels = shortcut_labels.to(device)

            scores = model(images)
            loss = loss_fn(scores, labels, shortcut_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            n += len(labels)
        history.append(total_loss / n)
        print(f"epoch {epoch + 1}: loss {history[-1]:.4f}")

    return history


def save_checkpoint(model, path):
    """Saves the trained weights of the model in a file, creating its folder if needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(model, path, device=None):
    """Loads saved weights into the model and moves it to the GPU or the CPU."""
    device = device or get_device()
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    return model
