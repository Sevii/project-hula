"""Build and verify a versioned maze SFT supplement from training families only."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

from tokenizers import Tokenizer

from scripts.loop_fuel.schema import check, digest, encode, fingerprint, sides
from shared.evaluation.maze import generate, move
from shared.evaluation.maze.runner import prompt

from . import TOKENIZER, TOKENIZER_SHA
from .corpus import check_pair, examples, load, partition, record
from .holdouts import board_key, opening
from .layouts import Retry, actions, candidate, layout_id, pack, pick, unpack
from .observations import parse
from .reuse import PARENT
from .rl.boards import Roster
from .rl.environment import MazeEnv, Start
from .rl.readiness import POOLS, pool_files, probe_starts
from .rollout import _held_out_prompts, audit_rollouts, dfs_goal_policy

VERSION = "maze_recovery_v1"
SEED = 20261228
# Quotas in complete families. The two fork categories are single decisions.
PLAN = {
    "train": {
        "visible": {1: 250},
        "memory": {6: 250, 8: 250},
        "control": {6: 125, 8: 125},
    },
    "dev": {"visible": {1: 100}, "memory": {6: 50, 8: 50}, "control": {6: 25, 8: 25}},
    "transfer": {"memory": {10: 50, 12: 50}},
}
FORKS = ("hard_exhausted_fork", "hard_remaining_branch")


def visible_pair(rng):
    """Same walk, two adjacent goals. Only one calls for the first open exit."""
    board = generate(rng.randint(5, 9), rng.getrandbits(48), rng.randrange(4))
    pos = pick(rng, [p for p, e in board.edges.items() if len(e) >= 3])
    exits = [d for d, n in board.view(pos).items() if n]
    entrance, other = rng.sample(exits[1:], 2)
    walk = [pos, move(pos, entrance)]
    for _ in range(rng.randint(3, 24)):
        options = sorted(board.edges[walk[-1]] - {walk[-2]})
        if not options:
            break
        walk.append(rng.choice(options))
    if len(walk) < 5:
        raise Retry
    path = actions(walk[::-1])
    goals = [exits[0], other]
    rng.shuffle(goals)
    return [
        pack(replace(board, start=walk[-1], goal=move(pos, d)), path) for d in goals
    ]


def first_open(text):
    _, history = parse(text)
    return next(d for d, n in history[-1]["view"].items() if n)


def make_pair(pair, kind, depth, split):
    rows = [
        record(text, kind, depth, split)
        for _, text in examples(pair, verify_route=True)
    ]
    check_pair(rows, kind, depth)
    if kind == "visible":
        check(
            sum(first_open(r["prompt"]) == r["answer"] for r in rows) == 1,
            "unmatched goal pair",
        )
    return [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows]


def stats(groups):
    by_kind = {}
    for group in groups:
        key = f"{group['kind']}/{group['delay']}"
        counts = by_kind.setdefault(key, Counter())
        counts["families"] += 1
        for r in group["rows"]:
            counts["rows"] += 1
            counts[r["answer"]] += 1
            counts["first_open"] += int(first_open(r["prompt"]) == r["answer"])
    return by_kind


def rotated_fork(row, history, turns, protected):
    """Replay the *actions*, including wall hits, in a rotated world."""
    board = generate(row["size"], row["board_seed"], (row["rotation"] + turns) % 4)
    check(board_key(board) == row["board_key"], "fork geometry changed")
    if opening(board) in protected:
        return None

    def rotate(d):
        return "NESW"[("NESW".index(d) + turns) % 4]

    env = MazeEnv(Start(board))
    obs, _ = env.reset()
    for h in history[:-1]:
        obs, *_ = env.step(rotate(h["action"]))
        check(not env.stop, "fork past terminal")
    answer = rotate(row["answer"])
    check(
        dfs_goal_policy(board.goal, obs["history"])[0] == answer, "fork answer changed"
    )
    return {"prompt": prompt(board.goal, obs["history"]), "answer": answer}


def select_forks(hard, rng, used, prompts, protected):
    remaining = Counter({(kind, d): 125 for kind in FORKS for d in "NESW"})
    groups = []
    for row in hard:
        kind = row["kind"]
        if kind not in FORKS or row["board_key"] in used:
            continue
        _, history = parse(row["prompt"])
        position = history[-1]["position"]
        visits = sum(h["position"] == position for h in history)
        exits = [d for d, n in history[-1]["view"].items() if n]
        visited = {h["position"] for h in history}
        new = sum(move(position, d) not in visited for d in exits)
        if new > 1:
            continue
        check(
            len(exits) >= 3
            and visits >= (3 if kind == FORKS[0] else 2)
            and new == int(kind == FORKS[1]),
            "wrong fork category",
        )
        for turns in rng.sample(range(4), 4):
            d = "NESW"[("NESW".index(row["answer"]) + turns) % 4]
            if not remaining[kind, d]:
                continue
            label = rotated_fork(row, history, turns, protected)
            if label is None or label["prompt"] in prompts:
                continue
            remaining[kind, d] -= 1
            used.add(row["board_key"])
            prompts.add(label["prompt"])
            groups.append(
                {
                    "kind": kind,
                    "delay": 0,
                    "layouts": [row["board_key"]],
                    "rows": [label],
                }
            )
            break
        if not any(remaining.values()):
            return groups
    raise ValueError(f"unfilled fork quotas {remaining}")


def supplement(pilot, root):
    rng = Random(SEED)
    tok = Tokenizer.from_file(str(TOKENIZER))
    roster = Roster(pilot)
    route_file, hard_file = pool_files(root)
    hard = audit_rollouts(pilot, hard_file.parent, route_file)
    used = roster.excluded.copy()
    prompts = _held_out_prompts(pilot)
    prompts.update(s["prompt"] for g in load(pilot, "train") for s in sides(g))
    with route_file.open() as stream:
        for line in stream:
            row = json.loads(line)
            prompts.add(row["prompt"])
            used.add(row["board_key"])
    # Protect the exact live probe and future thirty-group comparison.
    batches = roster.schedule(steps=30, seed=1729, batch_size=2, source="mixed")
    for tier in probe_starts(roster, root).values():
        batches.extend(tier)

    used.update(board_key(s.board) for batch in batches for s in batch)
    result = {s: [] for s in PLAN}
    rejected = Counter()
    rng.shuffle(hard)
    result["train"] = select_forks(hard, rng, used, prompts, roster.holdouts.openings)
    prompts.update(r["prompt"] for r in hard)
    used.update(r["board_key"] for r in hard)
    protected = fingerprint(sorted(used))
    for split, plan in PLAN.items():
        # An equally frequent correct direction on every goal pair across a split.
        n = plan.get("visible", {}).get(1, 0)
        target = Counter(
            {"NS": n // 4, "NW": n // 2 - n // 4, "ES": n // 2 - n // 4, "EW": n // 4}
        )
        bucket = {"train": "train", "dev": "val", "transfer": "long"}[split]
        for kind, delays in plan.items():
            for depth, count in delays.items():
                for _ in range(count):
                    for _ in range(10000):
                        try:
                            pair = (
                                visible_pair(rng)
                                if kind == "visible"
                                else candidate(rng, kind, depth)
                            )
                        except Retry:
                            rejected["scaffold"] += 1
                            continue
                        ids = {layout_id(p[0]) for p in pair}
                        if ids & used or partition(ids) != bucket:
                            rejected["split_or_layout"] += 1
                            continue
                        if any(
                            opening(unpack(p)[0]) in roster.holdouts.openings
                            for p in pair
                        ):
                            rejected["opening"] += 1
                            continue
                        rows = make_pair(pair, kind, depth, split)
                        if kind == "visible":
                            combo = "".join(sorted(r["answer"] for r in rows))
                            if not target[combo]:
                                rejected["goal_balance"] += 1
                                continue
                        if any(r["prompt"] in prompts for r in rows):
                            rejected["prompt"] += 1
                            continue
                        if kind == "visible":
                            target[combo] -= 1
                        used.update(ids)
                        prompts.update(r["prompt"] for r in rows)
                        result[split].append(
                            {
                                "kind": kind,
                                "delay": depth if kind != "visible" else 0,
                                "layouts": sorted(ids),
                                "rows": rows,
                            }
                        )
                        break
                    else:
                        raise ValueError(f"unable to fill {split} {kind} {depth}")
        rng.shuffle(result[split])
    for groups in result.values():
        for g in groups:
            for r in g["rows"]:
                check(
                    len(tok.encode(r["prompt"], add_special_tokens=False).ids) <= 980,
                    "overlong recovery prompt",
                )
    return result, {
        "version": VERSION,
        "seed": SEED,
        "source": "Hula procedural MazeEval and audited v3 training forks",
        "generator_sha256": digest(Path(__file__)),
        "pilot_manifest_sha256": digest(pilot / "manifest.json"),
        "pools": POOLS,
        "tokenizer": TOKENIZER_SHA,
        "holdouts": roster.holdouts.metadata(),
        "protected_before_pairs": protected,
        "rejected": dict(rejected),
        "splits": {s: stats(groups) for s, groups in result.items()},
    }


def release(pilot, root, out, *, build=False, expected_sha=None):
    """Replay the deterministic generator, including private boards, on every load."""
    manifest = out / "manifest.json"
    if build:
        check(not out.exists(), "refusing to overwrite release")
    elif expected_sha is not None:
        check(digest(manifest) == expected_sha, "wrong recovery manifest")
    groups, info = supplement(pilot, root)
    if build:
        out.mkdir(parents=True, exist_ok=False)
    info["files"] = {}
    for split, items in groups.items():
        path = out / f"{split}.jsonl"
        encoded = "".join(encode(g) + "\n" for g in items).encode()
        if build:
            with path.open("xb") as f:
                f.write(encoded)
        check(path.read_bytes() == encoded, f"changed {split} examples")
        info["files"][path.name] = digest(path)
    if build:
        with manifest.open("x") as f:
            f.write(json.dumps(info, sort_keys=True, indent=2) + "\n")
    check(json.loads(manifest.read_text()) == info, "changed recovery metadata")
    return groups


def units(groups):
    """Pack 1,500 indivisible two-decision units. No metadata reaches the model."""
    pairs = [g["rows"] for g in groups if len(g["rows"]) == 2]
    forks = [[g["rows"][0] for g in groups if g["kind"] == k] for k in FORKS]
    pairs.extend(zip(*forks, strict=True))
    check(len(pairs) == 1500, "wrong recovery pool")
    Random(SEED + 1).shuffle(pairs)
    return [(r["prompt"], [], r["answer"], 0) for p in pairs for r in p]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "audit"))
    parser.add_argument("--pilot", type=Path, default=PARENT)
    parser.add_argument("--root", type=Path, default=Path("data/loop_fuel"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/loop_fuel/maze_recovery_v1")
    )
    args = parser.parse_args()
    groups = release(args.pilot, args.root, args.out, build=args.command == "build")
    print(len(units(groups["train"])), digest(args.out / "manifest.json"))
