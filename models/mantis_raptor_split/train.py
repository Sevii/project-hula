"""Train Mantis-Raptor-Split from scratch or resume a Split training checkpoint."""

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.mantis_raptor_split.config import (
    SPLIT_FORMS,
    MantisRaptorSplitModelConfig,
    MantisRaptorSplitTrainConfig,
)
from models.mantis_raptor_split.model import MantisRaptorSplitTransformer


def parse_args(argv=None):
    return parse_pretrain_args(
        argv,
        __doc__,
        MantisRaptorSplitTrainConfig,
        MantisRaptorSplitModelConfig,
        model_options={
            "split_form": {"choices": SPLIT_FORMS},
            "split_lr_mult": {"type": float},
        },
        dense_decode=False,
        continue_from_pilot=MantisRaptorSplitTrainConfig.continue_from_pilot,
    )


def run_training(cfg: MantisRaptorSplitTrainConfig):
    return run_mantis50_training(cfg, MantisRaptorSplitTransformer)


if __name__ == "__main__":
    run_training(parse_args())
