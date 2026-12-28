"""Make blind test packets, run live episodes and grade the submitted choices."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from shared.evaluation import maze

from . import OUTPUT

PILOT = OUTPUT / "pilot"
TEST = PILOT / "luna_sample"
NAMES = ("amber", "jade", "indigo")
SEED = 20261226


def read(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def prepare():
    rng = Random(SEED)
    groups = defaultdict(list)
    for split in ("val", "long", "control"):
        for pair in read(PILOT / f"{split}.jsonl"):
            kind = pair["a"]["template_id"]
            groups[kind, pair["depth"]].append(pair)
    plan = [("forced", 1, 2), ("visible", 1, 2)]
    plan += [("memory", d, 2) for d in (2, 4, 6, 8)]
    plan += [("chain", d, 1) for d in (1, 2, 3, 4)]
    plan += [("nested", d, 1 + int(d == 3)) for d in (1, 2, 3)]
    plan += [("control", d, 2) for d in (6, 8)]
    pairs = [pair for kind, d, n in plan for pair in rng.sample(groups[kind, d], n)]
    rng.shuffle(pairs)
    packets = {name: [] for name in NAMES}
    for i, pair in enumerate(pairs):
        order = ["a", "b"]
        rng.shuffle(order)
        # Each twin goes to a different agent. No labels or pair keys in packets.
        for j, side in enumerate(order):
            packets[NAMES[(i + j) % 3]].append(pair[side])
    TEST.mkdir(exist_ok=False)
    roster = {}
    for name, rows in packets.items():
        rng.shuffle(rows)
        roster[name] = [row["record_id"] for row in rows]
        text = "".join(
            f"\n--- {i:02} ---\n{row['prompt']}" for i, row in enumerate(rows, 1)
        )
        (TEST / f"{name}.txt").write_text(text)
    (TEST / "roster.json").write_text(json.dumps(roster, indent=2) + "\n")
    print({name: len(rows) for name, rows in packets.items()})


class AwaitMove(Exception):
    pass


def episode(name, game, moves):
    """The first six independent layouts from evaluate.fresh, in order."""
    i = NAMES.index(name) * 2 + game - 1
    board = maze.generate(4 + i % 3, 41729 + i, i % 4)

    def choose(goal, history, _):
        if len(history) > len(moves):
            raise AwaitMove(goal, history)
        return moves[len(history) - 1]

    try:
        result = maze.play(board, choose)
    except AwaitMove as pending:
        goal, history = pending.args
        return {"stop": None, "goal": goal, "history": history}
    if result["steps"] != len(moves):
        raise ValueError("round already finished")
    return result


def play(name, game, action):
    p = TEST / f"{name}_{game}.txt"
    moves = p.read_text().strip() if p.exists() else ""
    state = episode(name, game, moves + action)
    if action:
        with p.open("a") as target:
            target.write(action)
    if state["stop"]:
        print(
            state["stop"],
            "after",
            state["steps"],
            "attempts, wall hits",
            state["wall_hits"],
        )
        return
    x, y = state["goal"]
    print(
        f"Reach ({x},{y}). Move one cell. N decreases y, E increases x, S increases y, W decreases x."
    )
    print("Numbers show open cells before a wall. 0 means blocked. Avoid loops.")
    print("Reply with N, E, S or W.")
    print("(x,y) N E S W move")
    for t in state["history"]:
        u, v = t["position"]
        print(
            f"({u},{v})", *(t["view"][d] for d in maze.DIRECTIONS), t.get("action", "")
        )


def grade(baseline):
    """Join the anonymized rows and replay each actual turn before reporting."""
    roster = json.loads((TEST / "roster.json").read_text())
    answers = json.loads((TEST / "submissions.json").read_text())
    submitted = {}
    for name in NAMES:
        letters = "".join(answers[name].split())
        if len(letters) != 16 or set(letters) - set(maze.DIRECTIONS):
            raise ValueError("expected 16 compass directions")
        for i, (rid, d) in enumerate(zip(roster[name], letters, strict=True), 1):
            if rid in submitted:
                raise ValueError("duplicate question")
            submitted[rid] = (name, i, d)
    ref = {
        r["pair_id"]: r
        for r in read(baseline / "decisions.jsonl")
        if r["condition"] == "full" and r["r"] == 12
    }
    counts = defaultdict(Counter)
    agents = defaultdict(Counter)
    rows = []
    errors = Counter()
    for split in ("val", "long", "control"):
        for group in read(PILOT / f"{split}.jsonl"):
            twins = [group["a"], group["b"]]
            if not any(t["record_id"] in submitted for t in twins):
                continue
            a, b = [submitted[t["record_id"]] for t in twins]
            if a[0] == b[0]:
                raise ValueError("twins in one packet")
            recorded = ref[group["pair_id"]]
            kind = twins[0]["template_id"]
            key = "long_memory" if split == "long" else kind
            if recorded["gold"] != [t["answer"] for t in twins]:
                raise ValueError("baseline label mismatch")
            outcomes = []
            for side, t, (name, i, d), base in zip(
                "ab", twins, (a, b), recorded["picks"], strict=True
            ):
                if (
                    f"--- {i:02} ---\n{t['prompt']}"
                    not in (TEST / f"{name}.txt").read_text()
                ):
                    raise ValueError("prompt mismatch")
                right = d == t["answer"]
                agents[name].update(rows=1, correct=int(right))
                outcomes.append(right)
                error = None
                if kind in ("memory", "control") and not right:
                    _, back, first, last = t["trace"]
                    error = {
                        back[-1]: "entrance",
                        first[-1]: "earlier_dead_end",
                        last[-1]: "last_dead_end",
                    }[d]
                    if kind == "memory":
                        errors[error] += 1
                rows.append(
                    {
                        "id": t["record_id"],
                        "pair": group["pair_id"],
                        "side": side,
                        "task": key,
                        "depth": t["depth"],
                        "agent": name,
                        "item": i,
                        "luna": d,
                        "gold": t["answer"],
                        "path_a": base,
                        "wrong_branch": error,
                    }
                )
            counts[key].update(
                rows=2,
                pairs=1,
                correct=sum(outcomes),
                both=int(all(outcomes)),
                path_a=sum(
                    x == y
                    for x, y in zip(recorded["picks"], recorded["gold"], strict=True)
                ),
                path_a_both=int(recorded["picks"] == recorded["gold"]),
            )
    if len(rows) != 48:
        raise ValueError("missing responses")
    positions = Counter()
    for group_counts in counts.values():
        positions.update(group_counts)
    report = {
        "seed": SEED,
        "model": "gpt-6-luna",
        "baseline": baseline.name,
        "positions": positions,
        "by_task": counts,
        "agents": agents,
        "memory_errors": errors,
    }
    # Each agent can only retest positions whose two twins were both absent
    # from that agent's initial packet. The probe uses side A in corpus order.
    followup = TEST / "followup.json"
    if followup.exists():
        answers = json.loads(followup.read_text())
        probes = []
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            if a["task"] not in ("memory", "long_memory"):
                continue
            (name,) = set(NAMES) - {a["agent"], b["agent"]}
            letter = answers[name][0]
            answers[name] = answers[name][1:]
            if letter not in maze.DIRECTIONS:
                raise ValueError("invalid follow-up response")
            probes.append(
                {
                    "id": a["id"],
                    "agent": name,
                    "luna": letter,
                    "gold": a["gold"],
                    "batch": a["luna"],
                }
            )
        if len(probes) != 8 or any(answers.values()):
            raise ValueError("wrong follow-up count")
        report["followup"] = {
            "rows": len(probes),
            "batch_correct": sum(p["batch"] == p["gold"] for p in probes),
            "single_correct": sum(p["luna"] == p["gold"] for p in probes),
            "items": probes,
        }
    results = list(read(baseline / "episodes.jsonl"))
    by_id = {(r["seed"], r["policy"]): r for r in results}
    episodes = []
    for name in NAMES:
        for game in (1, 2):
            moves = (TEST / f"{name}_{game}.txt").read_text().strip()
            result = episode(name, game, moves)
            if not result["stop"]:
                raise ValueError("unfinished game")
            data = {
                k: result[k]
                for k in (
                    "seed",
                    "rotation",
                    "size",
                    "optimal",
                    "steps",
                    "stop",
                    "wall_hits",
                    "revisits",
                )
            }
            data.update(agent=name, game=game, moves=moves)
            for key in ("one_move", "dfs", "model"):
                r = by_id[result["seed"], key]
                if tuple(r["goal"]) != result["goal"] or any(
                    r[k] != result[k] for k in ("rotation", "size", "optimal")
                ):
                    raise ValueError("wrong board in baseline")
                data[key] = {
                    "stop": r["stop"],
                    "attempts": r["steps"],
                    "wall_hits": r["wall_hits"],
                }
            episodes.append(data)
    report["live"] = {
        "episodes": len(episodes),
        "solved": sum(g["stop"] == "goal" for g in episodes),
        "attempts": sum(g["steps"] for g in episodes),
        "walls": sum(g["wall_hits"] for g in episodes),
        "optimal_wins": sum(
            g["stop"] == "goal" and g["steps"] == g["optimal"] for g in episodes
        ),
        **{
            key: sum(g[key]["stop"] == "goal" for g in episodes)
            for key in ("one_move", "dfs", "model")
        },
    }
    print(json.dumps(report, indent=2))
    report.update(episodes=episodes, items=rows)
    (TEST / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    sub.add_parser("prepare")
    score = sub.add_parser("grade")
    score.add_argument("baseline", type=Path)
    game = sub.add_parser("play")
    game.add_argument("name", choices=NAMES)
    game.add_argument("game", type=int, choices=(1, 2))
    game.add_argument("action", choices=list("NESW") + [""], default="", nargs="?")
    args = cli.parse_args()
    if args.mode == "play":
        play(args.name, args.game, args.action)
    elif args.mode == "grade":
        grade(args.baseline)
    else:
        prepare()


if __name__ == "__main__":
    main()
