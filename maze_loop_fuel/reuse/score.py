"""Grade blind completions. Compute episode rewards strictly on the training roster."""

import json
import os
import subprocess
from collections import Counter, defaultdict

from scripts.loop_fuel.schema import check, digest
from scripts.prepare_icot_data import render_icot_target

from .. import ROOT
from ..layouts import unpack
from ..lua_policy.__main__ import InvalidPolicy, run
from ..observations import infer, replay
from .build import PROGRAMS, checked
from .positions import Position, resume, rows
from .programs import HEADER, literal


def passes(completion, tests):
    """Fresh Lua VM with separate globals for candidate code and trusted assertions."""
    if not completion.strip() or len(completion) > 8192:
        return False
    assertions = "\n".join(
        f"assert(scan({literal(t['h'])}) == {json.dumps(t['expected'])})" for t in tests
    )
    try:
        proc = subprocess.run(
            [
                "node",
                ROOT / "scripts/lua_worker.mjs",
                ROOT / "data/lua_sft/lua.wasm",
                "--instructions",
            ],
            input=json.dumps(
                ["implementation", HEADER + completion, assertions, "", "scan", "", ""]
            ),
            text=True,
            capture_output=True,
            check=True,
            timeout=2,
            env={"PATH": os.environ["PATH"]},
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return False
    status, detail = json.loads(proc.stdout)
    check(status != "infra_unavailable", detail)
    return status == "ok"


def target(row):
    return "".join(render_icot_target(row["trace"], row["answer"], 0))


def grade(folder, split, predictions, partial=False):
    check(split in ("val", "long", "control"), "expected an evaluation split")
    keys = {r["id"]: r for r in rows(checked(folder, split + "/keys.jsonl"))}
    suites = (
        {
            r["program"]: r["tests"]
            for r in rows(checked(folder, split + "/tests.jsonl"))
        }
        if split == "val"
        else {}
    )
    scores = defaultdict(Counter)
    pairs = defaultdict(list)
    seen = set()
    for prediction in predictions:
        key = prediction["id"]
        output = prediction["output"]
        check(
            key in keys and key not in seen and isinstance(output, str),
            "unknown, duplicate or malformed prediction",
        )
        seen.add(key)
        row = keys[key]
        family = row["family"]
        stats = scores[family]
        if family in PROGRAMS:
            ok = passes(output, suites[row["source"]])
            kind = "picker" if row["source"].startswith("pick_") else "helper"
            stats[kind] += 1
            stats[kind + "_passed"] += int(ok)
        else:
            ok = output.strip() == target(row).strip()
            if family == "trace":
                stats["final_move_correct"] += int(
                    output.rsplit("|", 1)[-1].strip() == row["answer"]
                )
            pairs[family, row["pair_id"]].append(ok)
        stats.update(rows=1, correct=int(ok))
    check(seen and (partial or len(seen) == len(keys)), "incomplete submission")
    for (family, _), outcomes in pairs.items():
        check(len(outcomes) == 2, "include both twins even for a partial submission")
        scores[family].update(pairs=1, both=int(all(outcomes)))
    return {
        "split": split,
        "submitted": len(seen),
        "available": len(keys),
        "scores": scores,
    }


# Adapter permits the same generated scan(h) from a picker question to play a game.
ADAPTER = """
local function decide(h,gx,gy)
  local rows = {}
  for i,r in ipairs(h) do
    rows[i] = {r.x-gx,r.y-gy,r.N,r.E,r.S,r.W}
  end
  return scan(rows)
end
"""


def episode(item, source):
    board, moves = unpack(item["board"])
    h = replay(board, moves)
    _, correct, _, _ = infer(board.goal, h)
    case = Position({}, board, moves, h)
    try:
        outcome = resume(case, lambda goal, history: run(source, goal, history))
    except (InvalidPolicy, subprocess.CalledProcessError, json.JSONDecodeError):
        return {
            "stop": "invalid",
            "first_correct": False,
            "efficiency": 0,
            "wall_hits": 0,
        }
    first = outcome["history"][len(moves)]["action"]
    steps = outcome["steps"] - len(moves)
    distance = board.distances_to_goal()[h[-1]["position"]]
    return {
        "stop": outcome["stop"],
        "first_correct": first == correct,
        "wall_hits": outcome["wall_hits"],
        "efficiency": distance / steps if outcome["stop"] == "goal" else 0,
    }


def reward(folder, path, count=5, offset=0, scan=False):
    source = path.read_text()
    check(0 < len(source) <= 16384, "expected one short Lua function")
    if scan:
        source += ADAPTER
    groups = list(rows(checked(folder, "train/rewards.jsonl")))
    check(
        0 < count <= len(groups) and 0 <= offset < len(groups), "invalid reward batch"
    )
    results = []
    both = 0
    for i in range(count):
        group = groups[(offset + i) % len(groups)]
        outcomes = [episode(item, source) for item in group]
        both += int(all(o["first_correct"] for o in outcomes))
        results.extend(outcomes)
    n = len(results)
    first = sum(o["first_correct"] for o in results)
    solved = sum(o["stop"] == "goal" for o in results)
    efficiency = sum(o["efficiency"] for o in results) / n
    value = (
        0.25 * first / n + 0.25 * both / count + 0.25 * solved / n + 0.25 * efficiency
    )
    return {
        "sha256": digest(path),
        "split": "train",
        "pairs": count,
        "offset": offset,
        "first_correct": first,
        "both": both,
        "stops": Counter(o["stop"] for o in results),
        "wall_hits": sum(o["wall_hits"] for o in results),
        "efficiency": efficiency,
        "reward": value,
    }
