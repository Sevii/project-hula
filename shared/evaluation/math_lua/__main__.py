"""Run, regrade or compare the frozen math_lua_v1 suite."""

import argparse
import json
from pathlib import Path

from .lua import WASM, Sandbox
from .report import compare
from .runner import merge, regrade
from .suite import CHOICE_SPLITS, DEFAULT, SPLITS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    execute = sub.add_parser("run", help="Generate once, then grade")
    execute.add_argument("--ckpt", type=Path, required=True)
    execute.add_argument("--tokenizer", type=Path, required=True)
    execute.add_argument("--tokenizer-sha256", help="Original hash for legacy checkpoints")
    execute.add_argument("--split", choices=(*SPLITS, *CHOICE_SPLITS), default="smoke")
    execute.add_argument("--device", help="Defaults to CUDA if available, otherwise CPU")
    execute.add_argument("--passes", type=int, choices=(1, 2, 3), help="Gecko50 only")
    execute.add_argument("--depth", type=int, default=None, help="Universal recurrence depth override (cycles/r_burrow/n_passes)")
    execute.add_argument("--kernels", choices=("torch", "custom"), default="torch", help="Kernel backend for native checkpoints")
    execute.add_argument("--samples", type=int, default=1, help="Number of sampled rollouts for GSM8K maj@k/pass@k (default: 1 = greedy only)")
    execute.add_argument("--temperature", type=float, default=0.6)
    execute.add_argument("--top-p", type=float, default=0.95)
    execute.add_argument("--seed", type=int, default=1729, help="Seed for choice ordering or GSM8K sampling")
    execute.add_argument("--strip-think", action="store_true", help="Strip <think>...</think> blocks before grading")
    execute.add_argument("--chat", action="store_true", help="Separate pilot with SFT formatting")
    grade = sub.add_parser("regrade", help="Score saved generations with a new sandbox")
    grade.add_argument("run", type=Path)
    check = sub.add_parser("probe", help="Exercise positive and negative Lua controls")
    pair = sub.add_parser("compare", help="Primary minus baseline")
    pair.add_argument("primary", type=Path)
    pair.add_argument("baseline", type=Path)
    pair.add_argument(
        "--mode", choices=("checkpoint", "depth", "architecture", "repeat"), default="checkpoint"
    )
    combine = sub.add_parser("merge", help="Combine matching pilot and confirmation into full")
    combine.add_argument("pilot", type=Path)
    combine.add_argument("confirm", type=Path)
    for cmd in (execute, grade, check, combine):
        cmd.add_argument("--bundle", type=Path, default=DEFAULT)
        if cmd != check:
            cmd.add_argument("--output", type=Path, help="Run root, defaults to checkpoint directory")
        if cmd != combine:
            cmd.add_argument(
                "--lua", choices=("docker", "wasm", "none"), default="wasm" if cmd == check else "none"
            )
            cmd.add_argument("--image", help="Locally installed Lua 5.3 image for --lua docker")
            cmd.add_argument("--wasm", type=Path, default=WASM)
    args = parser.parse_args(argv)
    if args.command == "compare":
        print(json.dumps(compare(args.primary, args.baseline, args.mode), indent=2, allow_nan=False))
        return
    if args.command == "merge":
        merge(args)
        return
    if bool(args.image) != (args.lua == "docker"):
        parser.error("--lua docker and --image must be used together")
    if args.command == "probe":
        engine = Sandbox(args.bundle / "luaunit.lua", backend=args.lua, image=args.image, wasm=args.wasm)
        if not engine.info["available"] or not engine.probe(extended=True):
            raise SystemExit(f"Sandbox controls failed: {engine.info}")
        print(json.dumps(engine.info, indent=2))
    elif args.command == "run":
        from .generate import run

        run(args)
    else:
        regrade(args)


if __name__ == "__main__":
    main()
