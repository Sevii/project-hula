"""Build and audit Expedition splits, probe or train a local policy on CPU."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import monotonic

from . import manifest


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build", help="Save a new pilot manifest and solver report"
    )
    build.add_argument("--seed", type=int, default=1729)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument(
        "--routes-from",
        type=Path,
        help="Build longer routes excluding every family in this first manifest",
    )
    audit = commands.add_parser(
        "audit", help="Check manifest, topology and split sizes"
    )
    audit.add_argument("manifest", type=Path)
    audit.add_argument(
        "--against",
        type=Path,
        help="Verify route exclusions against the original manifest",
    )
    audit.add_argument(
        "--solve", action="store_true", help="Verify solver scores in every world"
    )
    compare = commands.add_parser(
        "compare", help="Verify frozen episodes and measure matched baselines"
    )
    compare.add_argument("manifest", type=Path)
    compare.add_argument("run", type=Path, help="Frozen probe output directory")
    compare.add_argument("--lua", type=Path, help="Also evaluate a Lua policy")
    compare.add_argument(
        "--ckpt", type=Path, help="Also measure the same parent greedily on CPU"
    )
    compare.add_argument("--out", type=Path, help="New JSON report")
    evaluation = commands.add_parser(
        "eval", help="Exact per-family evaluation, optionally paired"
    )
    evaluation.add_argument("manifest", type=Path)
    evaluation.add_argument(
        "--split", choices=("val", "test", "transfer"), default="val"
    )
    evaluation.add_argument("--tiers", type=int, nargs="+", choices=range(1, 6))
    evaluation.add_argument("--limit", type=int, help="First N families per tier")
    evaluation.add_argument("--threads", type=int, default=2)
    evaluation.add_argument("--brief", action="store_true")
    policies = evaluation.add_mutually_exclusive_group(required=True)
    policies.add_argument("--ckpt", type=Path)
    policies.add_argument("--baseline", choices=("solver", "adjacent"))
    evaluation.add_argument(
        "--parent", type=Path, help="Paired comparison with a frozen checkpoint"
    )
    evaluation.add_argument(
        "--out", type=Path, required=True, help="New JSON report including family rows"
    )
    teacher = commands.add_parser(
        "teacher", help="Export train-only optimal decisions for imitation"
    )
    teacher.add_argument("manifest", type=Path)
    teacher.add_argument("--out", type=Path, required=True)
    teacher.add_argument("--brief", action="store_true")
    probe = commands.add_parser(
        "probe", help="Sample a frozen checkpoint on train families only"
    )
    train = commands.add_parser("train", help="Run direct-action RLOO on CPU")
    smoke = commands.add_parser(
        "smoke", help="Test one CPU update in memory, then discard weights"
    )
    smoke.set_defaults(
        updates=1, max_groups=8, every=1, lr=3e-6, validation_limit=1, resume=False
    )
    for cmd in (probe, train, smoke):
        cmd.add_argument("manifest", type=Path)
        cmd.add_argument("--ckpt", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--seed", type=int, default=1729)
        cmd.add_argument(
            "--tiers",
            type=int,
            nargs="+",
            choices=(1, 2, 3),
            help="Default to available training tiers",
        )
        cmd.add_argument("--samples", type=int, default=4)
        cmd.add_argument("--threads", type=int, default=2)
        cmd.add_argument("--brief", action="store_true")
    probe.add_argument("--groups", type=int, default=64, help="Groups per tier")
    train.add_argument(
        "--updates", type=int, required=True, help="Target number of optimizer steps"
    )
    train.add_argument(
        "--max-groups",
        type=int,
        help="Stop after this many groups (default 4 per update)",
    )
    train.add_argument(
        "--every", type=int, default=25, help="Validate and save every N updates"
    )
    train.add_argument("--lr", type=float, default=3e-6)
    train.add_argument(
        "--validation-limit",
        type=int,
        help="Limit validation families per tier for smoke tests",
    )
    train.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        started = monotonic()
        prior = json.loads(args.routes_from.read_text()) if args.routes_from else None
        data, report = manifest.build(args.seed, routes_from=prior)
        args.out.mkdir(parents=True)
        write(args.out / "manifest.json", data)
        write(args.out / "analysis.json", report)
        entries = manifest.audit(data)
        print("Generation seconds", round(monotonic() - started, 2))
        print("Rejected", report["rejections"])
        print(
            "Pairs",
            dict(Counter(row["kind"] for row in report["labels"] if "kind" in row)),
        )
        checksum = data["sha256"]
    elif args.command == "audit":
        checksum, entries = manifest.load(args.manifest, against=args.against)
        if args.solve:
            for result in manifest.verify_solutions(entries):
                print(json.dumps(result), flush=True)
    elif args.command == "teacher":
        from .teacher import export

        print(json.dumps(export(args.manifest, args.out, brief=args.brief), indent=2))
        return
    elif args.command == "eval":
        if args.parent and not args.ckpt:
            parser.error("--parent requires --ckpt")
        if args.threads < 1 or (args.limit is not None and args.limit < 1):
            parser.error("Evaluation limits and threads must be positive")
        from .assessment import run

        results = run(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, results)
        for tier, report in results["tiers"].items():
            print(
                f"Tier {tier}  score {report['mean_score']:.3f}  regret {report['mean_regret']:.3f}  families {report['families']}"
            )
        return
    elif args.command == "compare":
        from .compare import compare

        results = compare(args.manifest, args.run, lua=args.lua, ckpt=args.ckpt)
        if args.out:
            write(args.out, results)
        print(json.dumps(results, indent=2))
        return
    else:
        _, entries = manifest.load(args.manifest)
        available = sorted({e.tier for e in entries if e.split == "train"})
        if not args.tiers:
            args.tiers = available[:1] if args.command == "smoke" else available
        if not args.tiers or set(args.tiers) - set(available):
            parser.error(f"Available training tiers are {available}")
        if (
            args.threads <= 0
            or args.samples < 2
            or len(set(args.tiers)) != len(args.tiers)
        ):
            parser.error("Use positive counts, at least two samples and unique tiers")
        if args.command == "probe":
            if args.groups <= 0:
                parser.error("Expected a positive group count")
            from .probe import run
        else:
            if (
                args.updates < 1
                or args.every < 1
                or not 0 < args.lr < 1
                or (args.max_groups is not None and args.max_groups < 1)
                or (args.validation_limit is not None and args.validation_limit < 1)
            ):
                parser.error("Invalid training settings")
            from .train import run

        print(json.dumps(run(args), indent=2))
        return
    print("Manifest", checksum)
    print("Families", dict(Counter(e.split for e in entries)))


if __name__ == "__main__":
    main()
