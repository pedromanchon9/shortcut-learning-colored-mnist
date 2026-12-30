import argparse
import csv
import os
import time
from functools import partial

from src.datasets.data_mitigations import get_mitigated_loaders
from src.training.evaluate import evaluate
from src.training.mitigations import reweighting_loss
from src.training.models import build_model
from src.training.train import save_checkpoint, set_seed, train

MODEL = "cnn"
EPOCHS = 5
BATCH_SIZE = 128
LR = 1e-3
P_TARGET = 0.5
UPWEIGHT = 10.0
SEEDS = (0, 1, 2)

MITIGATIONS = ("none", "augmentation", "rebalancing", "reweighting")
GRID = [(p, mitigation) for p in (0.9, 0.99) for mitigation in MITIGATIONS] + [(0.5, "none")]

COLUMNS = ["dataset", "shortcut", "p", "model", "mitigation", "seed", "epochs", "n_train",
           "acc_correlated", "acc_random", "acc_inverted", "acc_clean",
           "shortcut_rate", "gap"]


def run_one(p, mitigation, seed, epochs, n_train):
    """Trains one model with the chosen shortcut strength p and mitigation, tests it and returns its
    results as a row of the table."""
    data_mitigation = "none" if mitigation == "reweighting" else mitigation
    loaders = get_mitigated_loaders(data_mitigation, batch_size=BATCH_SIZE, p=p, seed=seed,
                                    n_train=n_train, p_target=P_TARGET)
    loss_fn = partial(reweighting_loss, upweight=UPWEIGHT) if mitigation == "reweighting" else None

    set_seed(seed)
    images, _, _ = next(iter(loaders["train_biased"]))
    model = build_model(MODEL, images)
    train(model, loaders["train_biased"], epochs=epochs, lr=LR, loss_fn=loss_fn)

    if p == 0.99 and seed == 0 and n_train is None:
        checkpoint_path = f"checkpoints/{mitigation}_p{int(p * 100):03d}_seed{seed}.pth"
        save_checkpoint(model, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    aligned = evaluate(model, loaders["test_aligned"])
    conflicting = evaluate(model, loaders["test_conflicting"])
    row = {
        "dataset": "mnist",
        "shortcut": "color",
        "p": p,
        "model": "smallcnn",
        "mitigation": mitigation,
        "seed": seed,
        "epochs": epochs,
        "n_train": len(loaders["train_biased"].dataset),
        "acc_correlated": aligned["accuracy"],
        "acc_random": evaluate(model, loaders["test_random"])["accuracy"],
        "acc_inverted": conflicting["accuracy"],
        "acc_clean": evaluate(model, loaders["test_clean"])["accuracy"],
        "shortcut_rate": conflicting["shortcut_rate"],
        "gap": aligned["accuracy"] - conflicting["accuracy"],
    }
    return {key: round(value, 4) if isinstance(value, float) else value for key, value in row.items()}


def main():
    """Trains and tests every combination of shortcut strength, mitigation and seed, and saves the
    results in a CSV file."""
    parser = argparse.ArgumentParser(
        description="Run the full mitigation grid and write one row per run to results/results.csv.")
    parser.add_argument("--quick", action="store_true",
                        help="5000 training images, 1 epoch, 1 seed (only to check the code)")
    args = parser.parse_args()

    if args.quick:
        epochs, n_train, seeds, path = 1, 5000, SEEDS[:1], "results/results_quick.csv"
    else:
        epochs, n_train, seeds, path = EPOCHS, None, SEEDS, "results/results.csv"

    os.makedirs(os.path.dirname(path), exist_ok=True)
    runs = [(p, mitigation, seed) for p, mitigation in GRID for seed in seeds]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for i, (p, mitigation, seed) in enumerate(runs, start=1):
            print(f"=== run {i}/{len(runs)}: p={p} mitigation={mitigation} seed={seed}")
            start = time.time()
            row = run_one(p, mitigation, seed, epochs, n_train)
            writer.writerow(row)
            f.flush()
            print(f"acc correlated {row['acc_correlated']:.3f} | random {row['acc_random']:.3f} | "
                  f"inverted {row['acc_inverted']:.3f} | clean {row['acc_clean']:.3f} | "
                  f"{time.time() - start:.0f} s")

    print(f"saved {path}")


if __name__ == "__main__":
    main()
