"""Play Expedition. Send one letter per line, pipe a move list, or run a policy."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import ISLANDS, Expedition, evaluate, lua_policy, optimal


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", choices=ISLANDS, default="tiny")
    p.add_argument(
        "--variant",
        type=int,
        default=0,
        help="Map variation, independent of the weather",
    )
    layout = p.add_mutually_exclusive_group()
    layout.add_argument(
        "--island-seed",
        type=int,
        help="Generate a new topology at the selected level, independent of --seed",
    )
    layout.add_argument(
        "--route-seed",
        type=int,
        help="Generate a longer trip without adjacent loot, Easy through Expert",
    )
    p.add_argument(
        "--seed", type=int, help="Reproducible hidden world, random by default"
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="One public state per line, including the initial state",
    )
    p.add_argument("--brief", action="store_true", help="State only in text mode")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--moves",
        help="Apply exactly these letters and exit, including a partial route",
    )
    modes.add_argument(
        "--lua",
        type=Path,
        help="File defining local function decide(s), or - for stdin",
    )
    modes.add_argument(
        "--oracle", action="store_true", help="Plan from public information only"
    )
    modes.add_argument("--ckpt", type=Path, help="Trusted native Hula checkpoint")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--tokenizer-sha256")
    p.add_argument("--device", default="cpu")
    p.add_argument("--depth", type=int)
    p.add_argument(
        "--eval",
        action="store_true",
        help="Average a policy over every possible hidden world",
    )
    p.add_argument("--out", type=Path, help="Write a new browser replay for one trip")
    return p


def get_policy(args):
    if args.lua:
        return lua_policy(
            sys.stdin.read(16385) if str(args.lua) == "-" else args.lua.read_text()
        )
    if args.oracle:
        return optimal
    if args.ckpt:
        if not args.tokenizer:
            raise ValueError("--ckpt requires --tokenizer")
        from ..__main__ import checkpoint_policy

        policy, _ = checkpoint_policy(args)
        return lambda s: policy(s.brief() if args.brief else s.prompt(), s.actions)
    return None


def run(args):
    if args.eval and (args.out or args.seed is not None):
        raise ValueError("--eval uses every world. Omit --out and --seed.")
    level = args.level
    if args.island_seed is not None or args.route_seed is not None:
        if args.variant:
            raise ValueError("Choose a generated island or a demo variant")
        from ..rl.islands import generate, generate_route

        tier = tuple(ISLANDS).index(level) + 1
        level = (
            generate_route(tier, args.route_seed)
            if args.route_seed is not None
            else generate(tier, args.island_seed)
        )
    policy = get_policy(args)
    if args.eval:
        if not policy:
            raise ValueError("--eval requires --lua, --ckpt or --oracle")
        print(json.dumps(evaluate(policy, level, args.variant)))
        return
    game = Expedition(level, args.seed, args.variant)
    moves = iter(args.moves.upper()) if args.moves is not None else None
    while True:
        s = game.state
        if args.json:
            print(json.dumps(s.view(), separators=(",", ":")), flush=True)
        else:
            print(s.brief() if args.brief else s.prompt(), flush=True)
        if s.done:
            if moves is not None and next(moves, None) is not None:
                raise ValueError("Extra input after episode ended")
            break
        if policy:
            action = policy(s)
        elif moves is not None:
            action = next(moves, None)
            if action is None:
                break
        else:
            line = sys.stdin.readline()
            if not line:
                break
            action = line.strip().upper()
        try:
            game.step(action)
        except ValueError as exc:
            if policy or moves is not None:
                raise
            print(str(exc), file=sys.stderr, flush=True)
            continue
        if not args.json:
            print(">", action, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            json.dump(game.replay(), f, indent=2)
            f.write("\n")


def main():
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
