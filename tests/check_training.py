from functools import partial

from src.training.mitigations import reweighting_loss
from src.training.models import SmallCNN
from src.training.train import get_device, save_checkpoint, set_seed, train
from tests.fake_loaders import get_fake_loaders

if __name__ == "__main__":
    print("device:", get_device())
    loaders = get_fake_loaders()

    for train_name in ["train_clean", "train_biased"]:
        print(f"--- baseline, {train_name}")
        set_seed(42)
        model = SmallCNN()
        train(model, loaders[train_name], epochs=3)
        save_checkpoint(model, f"checkpoints/test_cnn_{train_name}.pt")

    print("--- reweighting, train_biased")
    set_seed(42)
    train(SmallCNN(), loaders["train_biased"], epochs=3, loss_fn=partial(reweighting_loss, upweight=10.0))
