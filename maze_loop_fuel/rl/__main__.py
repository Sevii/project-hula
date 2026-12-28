"""Maze RL pilot for Hula checkpoints. Uses local PyTorch and Node/WASM."""

import argparse
import json
from pathlib import Path

import torch

from scripts.loop_fuel.schema import check

from ..reuse import DEST, PARENT
from . import lua
from .boards import EVAL_SPLITS, Roster, batch_id
from .train import MODES, Recipe, evaluate, train, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PARENT)
    parser.add_argument("--reuse", type=Path, default=DEST)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("audit")
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--output", type=Path)
    smoke.add_argument(
        "--warm-lua",
        action="store_true",
        help="Run the separate two-example unrestricted generation check",
    )
    for cmd in ("train", "probe", "eval"):
        p = commands.add_parser(cmd)
        p.add_argument("mode", choices=MODES)
        p.add_argument("--ckpt", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--kernels", choices=("custom", "torch"), default="torch")
        p.add_argument("--microbatch", type=int, default=2)
        p.add_argument("--max-tokens", type=int, default=640)
        if cmd == "eval":
            p.add_argument(
                "--splits", choices=EVAL_SPLITS, nargs="+", default=["fresh", "tiny"]
            )
            p.add_argument(
                "--limit", type=int, help="Maximum games or complete pairs per split"
            )
        else:
            p.add_argument("--steps", type=int, default=30 if cmd == "train" else 2)
            p.add_argument("--group-size", type=int, default=4)
            p.add_argument(
                "--batch-size",
                type=int,
                default=1,
                help="Games or whole pairs per candidate",
            )
            p.add_argument(
                "--source", choices=("mixed", "games", "pairs"), default="mixed"
            )
            p.add_argument("--temperature", type=float, default=1.0)
            p.add_argument("--seed", type=int, default=1729)
            p.add_argument("--lr", type=float, default=3e-6)
            if cmd == "train":
                p.add_argument("--save-every", type=int, default=10)
                p.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    check(args.workers > 0, "Expected positive worker count")
    if args.device == "cpu":
        torch.set_num_threads(2)
    else:
        check(torch.cuda.is_available(), "CUDA unavailable")
    roster = Roster(args.pilot, args.reuse)
    common = {"device": args.device, "workers": args.workers}
    if args.cmd == "audit":
        lua.preflight()
        from scripts.loop_fuel.schema import fingerprint

        schedule = roster.schedule(steps=30, batch_size=2, seed=1729, source="mixed")
        result = {
            **roster.holdouts.metadata(),
            "schedule": fingerprint([batch_id(batch) for batch in schedule]),
            "training_pairs": len(roster.training_pairs()),
            "eval_episodes": {s: len(roster.evaluation(s)) for s in EVAL_SPLITS},
            "first_batch": batch_id(schedule[0]),
            "lua_wasm": "passed",
        }
    elif args.cmd == "smoke":
        from .smoke import program_smoke, smoke

        result = (program_smoke if args.warm_lua else smoke)(roster, **common)
        if args.warm_lua and not (result["updated"] and result["embedding_delta"] > 0):
            print(json.dumps(result, indent=2, allow_nan=False))
            raise RuntimeError(
                "No nonzero unrestricted Lua update. Inspect the sampled programs."
            )
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            write_json(args.output, result)
    elif args.cmd == "eval":
        check(
            args.microbatch >= 1 and args.max_tokens >= 1, "Invalid evaluation limits"
        )
        result = evaluate(
            roster,
            args.ckpt,
            args.out,
            args.mode,
            splits=args.splits,
            limit=args.limit,
            kernels=args.kernels,
            microbatch=args.microbatch,
            max_tokens=args.max_tokens,
            **common,
        )
    else:
        cfg = Recipe(**{k: getattr(args, k) for k in Recipe.__dataclass_fields__})
        result = train(
            roster,
            cfg,
            args.ckpt,
            args.out,
            kernels=args.kernels,
            save_every=getattr(args, "save_every", 10),
            resume=getattr(args, "resume", False),
            probe=args.cmd == "probe",
            **common,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
