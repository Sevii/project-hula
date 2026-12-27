"""Pretrain Mantis-Hive on the audited 100M pilot or fresh 2B schedule."""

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
        model_options={
            "memory_mode": {"choices": MEMORY_MODES, "help": "Hive memory control"}
        },
    )


def run_training(cfg: MantisHiveTrainConfig):
    return run_mantis50_training(cfg, MantisHiveTransformer)


if __name__ == "__main__":
    run_training(parse_args())
