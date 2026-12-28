"""Run the tiny MazeEval diagnostic on a native Hula checkpoint."""

import argparse
import json
from pathlib import Path

from . import baselines, suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt", type=Path)
    group.add_argument("--baselines", action="store_true", help="Only run random walkers and DFS")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tokenizer-sha256", help="Original hash for legacy checkpoints")
    parser.add_argument("--device", help="Defaults to CUDA when available, CPU otherwise")
    parser.add_argument("--depth", type=int, default=None, help="Universal recurrence depth override (cycles/r_burrow/n_passes)")
    parser.add_argument("--kernels", choices=("torch", "custom"), default="torch", help="Kernel backend for native checkpoints")
    parser.add_argument("--output", type=Path, help="Run root, defaults to the checkpoint directory")
    args = parser.parse_args()
    if args.baselines:
        print(json.dumps(baselines(suite()), indent=2))
    elif not args.tokenizer:
        parser.error("--ckpt requires --tokenizer")
    else:
        from .runner import run

        run(args)


if __name__ == "__main__":
    main()
