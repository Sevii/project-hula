"""Compatibility shim -> models.loop30.train."""

from models.loop30.train import *  # noqa: F401, F403
from shared.optim import evaluate_val_losses, save_checkpoint  # noqa: F401

if __name__ == "__main__":
    from models.loop30.train import parse_args, run_training

    run_training(parse_args())
