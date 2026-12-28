"""Train or resume Mantis-Raptor-Memory using the shared Mantis-50M pretraining CLI."""

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.mantis_raptor_memory.config import (
    MantisRaptorMemoryModelConfig,
    MantisRaptorMemoryTrainConfig,
)
from models.mantis_raptor_memory.model import MantisRaptorMemoryTransformer


def parse_args(argv=None):
    return parse_pretrain_args(
        argv,
        __doc__,
        MantisRaptorMemoryTrainConfig,
        MantisRaptorMemoryModelConfig,
        model_options={
            "memory_max_events": {"type": int},
        },
        dense_decode=False,
        continue_from_pilot=MantisRaptorMemoryTrainConfig.continue_from_pilot,
    )


def run_training(cfg: MantisRaptorMemoryTrainConfig):
    return run_mantis50_training(cfg, MantisRaptorMemoryTransformer)


if __name__ == "__main__":
    run_training(parse_args())
