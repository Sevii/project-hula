import json
from argparse import ArgumentParser
from pathlib import Path

from . import OUTPUT, PATH_A, ROOT


def main():
    cli = ArgumentParser(description="Isolated Maze Loop Fuel pilot")
    commands = cli.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--seed", type=int, default=1729)
    build.add_argument("--smoke", action="store_true")
    commands.add_parser("audit")
    commands.add_parser("schedule")
    smoke = commands.add_parser("smoke-update")
    smoke.add_argument("--ckpt", type=Path, default=PATH_A)
    train = commands.add_parser("train")
    train.add_argument("arm", choices=("continued", "direct", "drop"))
    train.add_argument("--ckpt", type=Path, default=PATH_A)
    train.add_argument(
        "--release", type=Path, default=ROOT / "data/loop_fuel/release_v1"
    )
    train.add_argument(
        "--shards", type=Path, default=ROOT.parent / "hula_shards/shards_8k"
    )
    train.add_argument("--out-dir", type=Path, default=None)
    train.add_argument("--kernels", choices=("torch", "custom"), default="torch")
    score = commands.add_parser("score")
    score.add_argument("--ckpt", type=Path, default=PATH_A)
    score.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    score.add_argument("--depths", nargs="+", type=int, default=None)
    score.add_argument("--eval-depth", type=int, default=None)
    score.add_argument("--episodes", type=int, default=36)
    score.add_argument(
        "--trace-pairs",
        type=int,
        default=10,
        help="validation pairs per task at eval depth (9 for Mantis, 12 for Trapdoor)",
    )
    score.add_argument("--out-dir", type=Path, default=None)
    score.add_argument("--kernels", choices=("torch", "custom"), default="torch")
    score.add_argument(
        "--causal-probe",
        action="store_true",
        help="Run Mantis-Turbo Gear B & 4-lane causal ablations on val + long",
    )
    cli.add_argument("--name", default="pilot")
    cli.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Explicit corpus directory (overrides maze_loop_fuel/outputs/<name>)",
    )
    args = cli.parse_args()
    if args.corpus is not None:
        folder = args.corpus
    else:
        if not args.name.isidentifier():
            cli.error("choose a simple local dataset name")
        folder = OUTPUT / args.name
    from . import corpus

    if args.command == "build":
        result = corpus.build(folder, args.seed, args.smoke)
    elif args.command == "smoke-update":
        from .train import smoke

        result = smoke(folder, args.ckpt)
    elif args.command == "train":
        from .train import train

        result = train(
            folder,
            args.arm,
            args.ckpt,
            args.release,
            args.shards,
            out_dir=args.out_dir,
            kernels=args.kernels,
        )
    elif args.command == "schedule":
        from .schedule import dry_run

        result = dry_run(folder)
        (folder / "schedule.json").write_text(json.dumps(result, indent=2) + "\n")
    elif args.command == "score":
        import torch

        from .evaluate import evaluate

        if args.device == "cpu":
            torch.set_num_threads(2)
        result = evaluate(
            folder,
            args.ckpt,
            args.device,
            tuple(args.depths) if args.depths is not None else None,
            args.episodes,
            args.trace_pairs,
            kernels=args.kernels,
            eval_depth=args.eval_depth,
            out_dir=args.out_dir,
            causal_probe=args.causal_probe,
        )
    else:
        result = corpus.audit(folder)
        (folder / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
