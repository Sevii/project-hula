"""Reuse the pilot as black-box tests for a single Lua policy, with no training."""

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from scripts.loop_fuel.schema import check, digest, sides
from shared.evaluation import maze

from .. import OUTPUT, ROOT
from ..observations import COMPASS

PILOT = OUTPUT / "pilot"
OUT = OUTPUT / "lua_policy"
REFERENCE = Path(__file__).with_name("reference.lua")


def row_text(t):
    x, y = t["position"]
    values = [f"x={x}", f"y={y}", *(f"{d}={t['view'][d]}" for d in COMPASS)]
    if "action" in t:
        values.append(f'move="{t["action"]}"')
    return "{" + ",".join(values) + "}"


class InvalidPolicy(Exception):
    pass


def run(source, goal, history):
    """Fresh pinned Lua VM per decision. No expected result or board sent to Lua."""
    h = "{" + ",".join(map(row_text, history)) + "}"
    call = f"\nprint((decide({h},{goal[0]},{goal[1]})))\n"
    try:
        proc = subprocess.run(
            ["node", ROOT / "scripts/lua_worker.mjs", ROOT / "data/lua_sft/lua.wasm"],
            input=source + call,
            capture_output=True,
            check=True,
            timeout=2,
            text=True,
            env={"PATH": os.environ["PATH"]},
        )
    except subprocess.TimeoutExpired as exc:
        raise InvalidPolicy("timeout") from exc
    status, value = json.loads(proc.stdout)
    if status != "ok":
        raise InvalidPolicy(f"{status}: {value[:160]}")
    if value not in maze.DIRECTIONS:
        raise InvalidPolicy(f"invalid action: {value[:80]!r}")
    return value


def grade(path, baseline):
    from ..layouts import unpack
    from ..observations import replay

    audit = json.loads((PILOT / "audit.json").read_text())
    for name, checksum in audit["files"].items():
        check(digest(PILOT / name) == checksum, "pilot data changed")
    boards = {}
    with (PILOT / "boards.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train":
                boards[r["pair_id"]] = r["boards"]
    source = path.read_text()
    stats = {}
    report = {"policy": str(path), "sha256": digest(path), "held_out": stats}
    try:
        for split in ("val", "long", "control"):
            c = Counter()
            stats[split] = c
            with (PILOT / f"{split}.jsonl").open() as f:
                for line in f:
                    group = json.loads(line)
                    pair = []
                    for data, row in zip(
                        boards[group["pair_id"]], sides(group), strict=True
                    ):
                        board, moves = unpack(data)
                        pred = run(source, board.goal, replay(board, moves))
                        pair.append(pred == row["answer"])
                    c.update(rows=2, correct=sum(pair), pairs=1, both=int(all(pair)))
            print(split, dict(c), flush=True)

        def decide(goal, history, _):
            return run(source, goal, history)

        report["tiny"] = maze.metrics([maze.play(b, decide) for b in maze.suite()])
        episodes = []
        report["episodes"] = episodes
        report["baseline"] = baseline.name
        with (baseline / "episodes.jsonl").open() as f:
            for line in f:
                old = json.loads(line)
                if old["policy"] != "model":
                    continue
                b = maze.generate(old["size"], old["seed"], old["rotation"])
                result = maze.play(b, decide)
                result["moves"] = "".join(t["action"] for t in result.pop("history"))
                episodes.append(result)
        check(len(episodes) == 36, "expected the 36-board baseline")
        report["stops"] = Counter(g["stop"] for g in episodes)
        report["wall_hits"] = sum(g["wall_hits"] for g in episodes)
        print("live", report["stops"], "wall hits", report["wall_hits"])
    except InvalidPolicy as e:
        report["stopped_on_error"] = str(e)
        print("stopped on first invalid result", str(e))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="reference or a generated policy directory name")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    check(args.name.isidentifier(), "invalid name")
    folder = OUT / args.name
    path = REFERENCE if args.name == "reference" else folder / "candidate.lua"
    baseline = args.baseline or max((PILOT / "scores").glob("*/episodes.jsonl")).parent
    result = grade(path, baseline)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
