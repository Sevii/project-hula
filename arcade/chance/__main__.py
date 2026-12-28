"""Play a chance game. Send one action per line. Seeds 0 and 1 are the paired demos."""

import argparse
import json
import sys
from pathlib import Path
from random import randrange

from . import NAMES, Chance, action_values, optimal


def run(args):
    game = Chance(
        args.game,
        args.level,
        args.seed,
        args.world if args.world is not None else randrange(1 << 48),
    )
    if args.values:
        print(json.dumps({a: str(q) for a, q in action_values(game.state).items()}))
        return
    choose = None
    if args.oracle:
        choose = optimal
    if args.lua:
        from ..expedition import lua_policy

        choose = lua_policy(args.lua.read_text())
    if args.ckpt:
        from ..__main__ import checkpoint_policy

        policy, _ = checkpoint_policy(args)

        def choose(s):
            return policy(s.prompt(), s.actions)

    moves = iter(args.moves.upper()) if args.moves is not None else None
    while True:
        s = game.state
        print(
            json.dumps(s.view(), separators=(",", ":")) if args.json else s.prompt(),
            flush=True,
        )
        if s.done:
            if moves is not None and next(moves, None) is not None:
                raise ValueError("Extra move after episode ended")
            break
        if choose:
            a = choose(s)
        elif moves is not None:
            a = next(moves, None)
            if a is None:
                break
        else:
            line = sys.stdin.readline()
            if not line:
                break
            a = line.strip().upper()
        try:
            game.step(a)
        except ValueError as exc:
            if moves is not None or choose:
                raise
            print(exc, file=sys.stderr)
            continue
        if not args.json:
            print(">", a)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x") as f:
            print(json.dumps(game.replay(), indent=2), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("game", choices=NAMES)
    p.add_argument("--level", type=int, choices=range(1, 6), default=1)
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Public scenario seed, use 2 or higher for generated play",
    )
    p.add_argument("--world", type=int, help="Private outcome seed. Random if omitted.")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--moves")
    mode.add_argument("--lua", type=Path)
    mode.add_argument("--oracle", action="store_true")
    mode.add_argument(
        "--values",
        action="store_true",
        help="Print exact expected opening scores and exit",
    )
    mode.add_argument("--ckpt", type=Path)
    p.add_argument(
        "--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json")
    )
    p.add_argument("--tokenizer-sha256")
    p.add_argument("--depth", type=int)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.values and args.out:
        p.error("No replay is created by --values")
    try:
        run(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
