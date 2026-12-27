"""Profile Mantis-Hive on the shared BF16 preflight workload."""

from models.mantis50.preflight import run_preflight
from models.mantis_hive.config import MANTIS_HIVE_EXACT_PARAMS
from models.mantis_hive.model import MantisHiveTransformer
from models.mantis_hive.train import parse_args


def check_gradients(model):
    latch = model.base.snapshot_latch
    for weight in (latch.wk.weight, latch.wv.weight):
        if not weight.grad.norm().item() > 0:
            raise RuntimeError("Missing snapshot gradient")


def main():
    run_preflight(
        parse_args, MantisHiveTransformer, MANTIS_HIVE_EXACT_PARAMS, check_gradients
    )


if __name__ == "__main__":
    main()
