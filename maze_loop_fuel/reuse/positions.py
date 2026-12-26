"""Sample whole twin groups. Derive supervision only from what was observed."""

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from random import Random

from scripts.loop_fuel.schema import check, digest, fingerprint, sides
from shared.evaluation import maze

from ..layouts import layout_id, reserved, unpack
from ..observations import COMPASS, infer, replay
from . import PARENT, SEED, SPLITS
from .programs import inputs


@dataclass
class Position:
    row: dict
    board: maze.Maze
    moves: str
    history: list

    @property
    def id(self):
        return self.row["record_id"]

    @property
    def tag(self):
        return self.row["template_id"]

    @property
    def answer(self):
        return self.row["answer"]


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def sources(parent=PARENT):
    manifest = json.loads((parent / "manifest.json").read_text())
    audit = json.loads((parent / "audit.json").read_text())
    files = manifest["files"]
    check(
        not manifest["smoke"] and files == audit["files"],
        "need the audited full maze pilot",
    )
    check(
        set(files) == {"boards.jsonl", *(s + ".jsonl" for s in SPLITS)},
        "missing source",
    )
    for name, checksum in files.items():
        check(digest(parent / name) == checksum, "changed maze source")
    return digest(parent / "manifest.json")


def sample(parent=PARENT):
    sources(parent)
    # Sample the same fraction in each training stratum, preserving all holdouts.
    rng = Random(SEED)
    boards = {b["pair_id"]: b for b in rows(parent / "boards.jsonl")}
    used, _ = reserved()
    prompts = set()
    histories = set()
    result = {s: [] for s in SPLITS}
    # Rendering relative coordinates can make otherwise distinct layouts coincide.
    # Reserve every validation history before choosing train pairs.
    for split in (*SPLITS[1:], "train"):
        strata = defaultdict(list)
        for pair in rows(parent / f"{split}.jsonl"):
            kind = pair["a"]["template_id"]
            strata[kind, 0 if kind == "nested" else pair["depth"]].append(pair)
        for groups in strata.values():
            remaining = len(groups)
            if split == "train":
                remaining = round(remaining / 10)
                rng.shuffle(groups)
            for group in groups:
                pid = group["pair_id"]
                meta = boards[pid]
                check(meta["split"] == split, "replay split mismatch")
                twins = []
                for row, data in zip(sides(group), meta["boards"], strict=True):
                    check(
                        row["split"] == split and row["pair_id"] == pid,
                        "mismatched split",
                    )
                    board, moves = unpack(data)
                    hist = replay(board, moves)
                    _, answer, trace, _ = infer(board.goal, hist)
                    check(
                        answer == row["answer"] and trace == row["trace"],
                        "observation label mismatch",
                    )
                    twins.append(Position(row, board, moves, hist))
                projected = {fingerprint(inputs(t)) for t in twins}
                if split == "train" and projected & histories:
                    continue
                histories.update(projected)
                keys = {layout_id(data[0]) for data in meta["boards"]}
                check(not keys & used, "layout reused")
                used.update(keys)
                for t in twins:
                    check(t.row["prompt"] not in prompts, "prompt overlap")
                    prompts.add(t.row["prompt"])
                result[split].append(twins)
                remaining -= 1
                if not remaining:
                    break
            check(not remaining, "not enough unique train histories")
    check(list(map(len, result.values())) == [600, 300, 150, 50], "unexpected sample")
    return result


def frontier(goal, history):
    """Continuation shared by both opening rules. Only the visited graph is known."""
    seen = {t["position"]: t["view"] for t in history}
    pos = history[-1]["position"]
    for d, n in seen[pos].items():
        q = pos
        for _ in range(n):
            q = maze.move(q, d)
            if q == goal:
                return d
    queue = deque([(pos, None)])
    closed = {pos}
    while queue:
        p, first = queue.popleft()
        for d in COMPASS:
            if not seen[p][d]:
                continue
            q = maze.move(p, d)
            if q not in seen:
                return first or d
            if q not in closed:
                closed.add(q)
                queue.append((q, first or d))
    raise ValueError("no frontier")


def resume(case, policy):
    """Replay prior actions inside the evaluator so budgets and visits carry over."""

    def choose(goal, h, _):
        i = len(h) - 1
        if i < len(case.moves):
            return case.moves[i]
        return policy(goal, h)

    return maze.play(case.board, choose)


def rollout(case, order):
    def rule(goal, h):
        if len(h) == len(case.history):
            return next(d for d in order if h[-1]["view"][d])
        return frontier(goal, h)

    result = resume(case, rule)
    path = result["history"][len(case.history) - 1 :]
    returned = any(t["position"] == path[0]["position"] for t in path[1:])
    return {
        "first": path[0]["action"],
        "stop": result["stop"],
        "steps": len(path),
        "returned": returned,
        "pass": result["stop"] == "goal" and not returned,
    }


def selection(twins):
    """Compare two different opening priorities and require a unique, observable winner."""
    if twins[0].tag == "forced":
        return None  # all legal priority orders would choose the same opening
    view = twins[0].history[-1]["view"]
    check(view == twins[1].history[-1]["view"], "different exits")
    rng = Random(fingerprint([SEED, twins[0].row["pair_id"]]))
    goals = [t.answer for t in twins]
    if goals[0] == goals[1]:
        goals[1] = rng.choice([d for d in COMPASS if view[d] and d != goals[0]])
    rng.shuffle(goals)
    orders = []
    for goal in goals:
        # Randomize blocked entries too. Supply the same two rules to both sides.
        while True:
            order = "".join(rng.sample(COMPASS, 4))
            if next(d for d in order if view[d]) == goal:
                orders.append(order)
                break
    runs = [[rollout(t, o) for o in orders] for t in twins]
    for t, options in zip(twins, runs, strict=True):
        if sum(r["pass"] for r in options) != 1:
            return None
        check(
            all(r["pass"] == (r["first"] == t.answer) for r in options),
            "hidden-only strategy label",
        )
    return orders, runs
