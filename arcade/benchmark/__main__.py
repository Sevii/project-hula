"""Run, replay or compare Arcade Benchmark v1 on CPU."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic

from .runner import evaluate, prompt_id, verify
from .suite import SKILL, TITLES


def lua_policy(source):
    """Adapt up to five allowed actions to the four-symbol sandbox transport."""
    from maze_loop_fuel.rl.lua import _call

    from ..expedition.lua import _literal

    if not source.strip() or len(source.encode()) > 16384:
        raise ValueError("Expected a nonempty Lua policy up to 16 KiB")

    def choose(text, actions):
        view = _literal({"text": text, "actions": actions})
        call = f"local a = decide({view})\n"
        # Only Codebreaker needs five choices. Check the ambiguous pair
        # in a fresh bounded VM with the identical public input.
        for symbols in (actions, actions[::4]):
            table = ",".join(
                f'["{key}"]="{code}"' for key, code in zip(symbols, "NESWN")
            )
            status, result = _call(source, call + "return ({" + table + "})[a]")
            if status != "ok":
                raise ValueError(f"Lua {status}: {result[:100]}")
            if len(symbols) <= 4 or result != "N":
                return symbols["NESW".index(result)]
        raise RuntimeError("Could not decode Lua choice")

    return choose


def stdio(text, actions):
    print(json.dumps({"text": text, "actions": actions}), flush=True)
    line = sys.stdin.readline()
    if not line:
        raise ValueError("Controller ended before the benchmark finished")
    return line.strip()


def controller(args):
    if args.ckpt:
        import torch

        from ..__main__ import checkpoint_policy

        torch.set_num_threads(args.threads)
        choose, meta = checkpoint_policy(args)
        return choose, {"type": "checkpoint", "threads": args.threads, **meta}
    if args.lua:
        source = args.lua.read_text()
        return lua_policy(source), {
            "type": "lua",
            "sha256": sha256(source.encode()).hexdigest(),
        }
    if args.stdio:
        return stdio, {"type": "stdio"}
    if args.baseline == "first":
        return (lambda text, actions: actions[0]), {"type": "first"}

    def random_action(text, actions):
        return Random(f"{args.seed}:{prompt_id(text, actions)}").choice(actions)

    return random_action, {"type": "random", "seed": args.seed}


def print_summary(result, stream):
    summary = result["summary"]
    print(
        f"Arcade v1   {result['split']}   {result['policy']['type']}   "
        f"{summary['cases']} cases   {len(result['decisions'])} distinct prompts",
        file=stream,
    )
    print(
        f"{'Game':18} {'Skill':22} {'Cases':>5}  {'Score':>6}     T1     T2     T3     T4     T5",
        file=stream,
    )
    for key, row in summary["games"].items():
        tiers = " ".join(f"{tier['score']:6.1f}" for tier in row["tiers"].values())
        print(
            f"{TITLES[key]:18} {SKILL[key]:22} {row['cases']:5}  {row['score']:6.2f} {tiers}",
            file=stream,
        )
    label = "Game score" if result["game"] else "Macro score"
    print(f"{label}  {summary['score']:.2f} / 100", file=stream)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("audit", help="Verify families, openings and solvability")
    run = commands.add_parser("run", help="Score a deterministic controller")
    run.add_argument("--split", choices=("smoke", "dev", "test"), default="dev")
    run.add_argument("--game", choices=TITLES)
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", choices=("first", "random"))
    mode.add_argument("--ckpt", type=Path, help="Trusted local Hula checkpoint")
    mode.add_argument("--lua", type=Path)
    mode.add_argument(
        "--stdio",
        action="store_true",
        help="One JSON request and one raw letter per line",
    )
    run.add_argument("--seed", type=int, default=1729, help="Random baseline only")
    run.add_argument("--threads", type=int, default=2)
    run.add_argument(
        "--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json")
    )
    run.add_argument("--tokenizer-sha256")
    run.add_argument("--depth", type=int)
    run.set_defaults(device="cpu")
    run.add_argument("--out", type=Path, help="Write a new replayable report")
    check = commands.add_parser(
        "verify", help="Recompute all scores from saved decisions"
    )
    check.add_argument("report", type=Path)
    compare = commands.add_parser("compare", help="Compare two verified reports")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    args = p.parse_args()
    try:
        if args.command == "audit":
            from .audit import audit

            print(json.dumps(audit(), indent=2))
            return
        if args.command == "verify":
            print_summary(verify(json.loads(args.report.read_text())), sys.stdout)
            return
        if args.command == "compare":
            from .compare import paired

            print(
                json.dumps(
                    paired(
                        json.loads(args.before.read_text()),
                        json.loads(args.after.read_text()),
                    ),
                    indent=2,
                )
            )
            return
        if args.threads < 1:
            p.error("--threads must be positive")
        if args.out and args.out.exists():
            p.error(f"Refusing to overwrite {args.out}")
        begin = monotonic()
        choose, policy = controller(args)

        def progress(key, count):
            if key.endswith("/1/0"):
                print(
                    f"{key}   {count} prompts   {monotonic() - begin:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

        result = evaluate(
            choose,
            policy=policy,
            split=args.split,
            game=args.game,
            progress=progress if args.ckpt or args.lua else None,
        )
        if args.out:
            args.out.parent.mkdir(exist_ok=True, parents=True)
            with args.out.open("x") as f:
                json.dump(result, f, indent=2, allow_nan=False)
                f.write("\n")
        print_summary(result, sys.stderr if args.stdio else sys.stdout)
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
