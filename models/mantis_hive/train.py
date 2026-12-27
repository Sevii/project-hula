"""Pretrain Mantis-Hive on a 100M pilot, a 1B continuation or a fresh 2B run."""

from models.mantis50.cli import custom_kernels, parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.mantis_hive.config import (
    MEMORY_MODES,
    MantisHiveModelConfig,
    MantisHiveTrainConfig,
)
from models.mantis_hive.model import MantisHiveTransformer

__all__ = ["custom_kernels", "parse_args", "run_training"]


def parse_args(argv=None):
    return parse_pretrain_args(
        argv,
        __doc__,
        MantisHiveTrainConfig,
        MantisHiveModelConfig,
        continue_from_pilot=MantisHiveTrainConfig.continue_from_pilot,
        model_options={
            "memory_mode": {"choices": MEMORY_MODES, "help": "Hive memory control"}
        },
    )


def run_training(cfg: MantisHiveTrainConfig):
    return run_mantis50_training(cfg, MantisHiveTransformer)


if __name__ == "__main__":
    run_training(parse_args())
