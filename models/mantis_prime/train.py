"""Pretrain Mantis-Prime on a 100M pilot, a 1B continuation or a fresh 2B schedule."""

from models.mantis50.cli import parse_pretrain_args
from models.mantis50.training import run_training as run_mantis50_training
from models.mantis_prime.config import MantisPrimeModelConfig, MantisPrimeTrainConfig
from models.mantis_prime.model import MantisPrimeTransformer


def parse_args(argv=None):
    return parse_pretrain_args(
        argv,
        __doc__,
        MantisPrimeTrainConfig,
        MantisPrimeModelConfig,
        continue_from_pilot=MantisPrimeTrainConfig.continue_from_pilot,
        model_options={
            "tie_sync": {
                "action": "store_true",
                "help": "Reuse one Sync block four times",
            },
            "n_routed_experts": {"type": int, "choices": (32, 64)},
            "top_k": {
                "type": int,
                "choices": (2, 4),
                "help": "Use 4 to match Raptor compute",
            },
        },
    )


def run_training(cfg: MantisPrimeTrainConfig):
    return run_mantis50_training(cfg, MantisPrimeTransformer)


if __name__ == "__main__":
    run_training(parse_args())
