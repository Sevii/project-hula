"""Standalone multi-task Maze Loop Fuel experiment."""

import argparse
import json
from pathlib import Path

from .. import PATH_A
from . import DEST, OUTPUT
from .build import build, example, panel
from .positions import rows
from .score import grade, reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=DEST.name)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    commands.add_parser("audit")
    commands.add_parser("panel")
    commands.add_parser("collate")
    commands.add_parser("example")
    commands.add_parser("smoke-update")
    p = commands.add_parser("predict")
    p.add_argument("run")
    p.add_argument("--ckpt", type=Path, default=PATH_A)
    p.add_argument(
        "--split", choices=("panel", "val", "long", "control"), default="panel"
    )
    g = commands.add_parser("grade")
    g.add_argument("predictions", type=Path)
    g.add_argument("--split", choices=("val", "long", "control"), default="val")
    g.add_argument("--partial", action="store_true")
    r = commands.add_parser("reward")
    r.add_argument("policy", type=Path)
    r.add_argument("--pairs", type=int, default=5)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument(
        "--scan",
        action="store_true",
        help="accept a complete scan(h) picker instead of decide(h,gx,gy)",
    )
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("choose an identifier for the output folder")
    folder = OUTPUT / args.name
    if args.command in ("build", "audit"):
        result = build(folder, audit=args.command == "audit")["splits"]
    elif args.command == "panel":
        result = panel(folder)
    elif args.command == "example":
        result = example(folder)
    elif args.command == "smoke-update":
        from .experiment import smoke_update

        result = smoke_update(folder)
    elif args.command == "collate":
        from .experiment import collate

        result = collate(folder)
    elif args.command == "predict":
        from .experiment import predict

        result = predict(folder, args.ckpt, args.run, args.split)
    elif args.command == "reward":
        result = reward(folder, args.policy, args.pairs, args.offset, args.scan)
    else:
        result = grade(folder, args.split, rows(args.predictions), args.partial)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
