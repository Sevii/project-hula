"""Train Mantis-Raptor-Asymmetric (32/32, A48 48/16, B48 16/48) from scratch or resume."""

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.mantis_raptor_asymmetric.config import (
    MantisRaptorAsymmetricModelConfig,
    MantisRaptorAsymmetricTrainConfig,
)
from models.mantis_raptor_asymmetric.model import MantisRaptorAsymmetricTransformer


def parse_args(argv=None):
    return parse_pretrain_args(
        argv,
        __doc__,
        MantisRaptorAsymmetricTrainConfig,
        MantisRaptorAsymmetricModelConfig,
        model_options={
            "n_routed_experts": {"type": int},
            "n_compare_experts": {"type": int},
            "common_init_seed": {"type": int},
        },
        dense_decode=False,
        continue_from_pilot=MantisRaptorAsymmetricTrainConfig.continue_from_pilot,
    )


def run_training(cfg: MantisRaptorAsymmetricTrainConfig):
    return run_mantis50_training(cfg, MantisRaptorAsymmetricTransformer)


if __name__ == "__main__":
    run_training(parse_args())
