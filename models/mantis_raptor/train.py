"""Run the Raptor 100M pilot, extend it to 1B, or train a fresh 2B model."""

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.mantis_raptor.config import (
    MantisRaptorModelConfig,
    MantisRaptorTrainConfig,
)
from models.mantis_raptor.model import MantisRaptorTransformer


def parse_args(argv=None):
    return parse_pretrain_args(
        argv,
        __doc__,
        MantisRaptorTrainConfig,
        MantisRaptorModelConfig,
        dense_decode=False,
        continue_from_pilot=MantisRaptorTrainConfig.continue_from_pilot,
    )


def run_training(cfg: MantisRaptorTrainConfig):
    return run_mantis50_training(cfg, MantisRaptorTransformer)


if __name__ == "__main__":
    run_training(parse_args())
