"""Build or re-audit the private maze pilot. Only train.jsonl goes to the sampler."""

import json
from collections import Counter
from random import Random

from tokenizers import Tokenizer

from scripts.loop_fuel.schema import (
    check,
    digest,
    encode,
    fingerprint,
    group,
    lengths,
    sides,
)
from shared.evaluation.maze import suite
from shared.evaluation.maze.runner import prompt

from . import TOKENIZER, TOKENIZER_SHA
from .holdouts import arcade_boards, board_key
from .layouts import Retry, candidate, layout_id, reserved, unpack
from .observations import direction, infer, parse, replay

FAMILY = "maze_navigation"
SPLITS = ("train", "val", "long", "control")


def tasks(split, smoke):
    """Quotas in pairs. A full training epoch is exactly 6000 twin groups."""
    k = 1 if smoke else (100 if split == "train" else 5)
    if split in ("long", "control"):
        return [
            (("control" if split == "control" else "memory"), d)
            for d in (6, 8)
            for _ in range((5 if split == "control" else 15) * k)
        ]
    return (
        [("forced", 1), ("visible", 1)] * (5 * k)
        + [("memory", 2), ("memory", 4)] * (15 * k)
        + [("chain", d) for d in range(1, 5)] * (4 * k)
        + [("nested", 1 + i % 3) for i in range(4 * k)]
    )


def partition(ids):
    # Hold both boards together. A second global check forbids reusing even
    # one member of a pair, including rotations/reflections and different goals.
    bucket = int(fingerprint(sorted(ids))[:2], 16) % 8
    return "val" if bucket == 0 else "long" if bucket == 1 else "train"


def exclusion():
    used, demo = reserved()
    used.update(map(board_key, arcade_boards().values()))
    demo_prompts = set()
    for data in demo:
        b, moves = unpack(data)
        demo_prompts.add(prompt(b.goal, replay(b, moves)))
    return used, demo_prompts, {(m.start, m.goal) for m in suite()}


def examples(pair, *, verify_route=False):
    for data in pair:
        b, moves = unpack(data)
        history = replay(b, moves)
        if verify_route:
            # Only after generation, independently check the observable decision
            # against the unique route on the hidden tree.
            here = history[-1]["position"]
            distances = b.distances_to_goal()
            best = min(b.edges[here], key=distances.get)
            check(
                direction(here, best) == infer(b.goal, history)[1], "inconsistent route"
            )
        yield (b.start, b.goal), prompt(b.goal, history)


def record(text, kind, depth, split):
    goal, history = parse(text)
    task, answer, trace, distance = infer(goal, history)
    expected = {"nested": "chain", "control": "memory"}.get(kind, kind)
    check(task == expected, "wrong task")
    if task == "chain":
        check(depth == distance, "incorrect chain depth")
    row = {
        "family": FAMILY,
        "primitive": {"memory": "memory_lookup", "chain": "tree_reduction"}.get(
            task, "state_machine"
        ),
        "template_id": kind,
        "depth": depth,
        "split": split,
        "prompt": text,
        "trace": trace,
        "answer": answer,
        "verifier": "maze_observation_v1",
    }
    return dict(row, record_id=fingerprint(row), pair_id=None)


def check_pair(rows, kind, depth):
    a, b = rows
    ga, ha = parse(a["prompt"])
    gb, hb = parse(b["prompt"])
    check(a["prompt"] != b["prompt"], "identical twins")
    check(
        (a["answer"] == b["answer"]) == (kind == "control"), "wrong label relationship"
    )
    check(len(a["trace"]) == len(b["trace"]), "trace mismatch")
    if kind == "visible":
        check(ha == hb and ga != gb, "goal intervention")
    elif kind != "forced":
        check(ga == gb and ha[-1] == hb[-1], "current observation leaks answer")
        ma, mb = [[t["action"] for t in h[:-1]] for h in (ha, hb)]
        check(Counter(ma) == Counter(mb), "action counts differ")
        if kind in ("memory", "control"):
            check(ha[-depth - 1 :] == hb[-depth - 1 :], "suffix differs")
            if kind == "memory":
                check(ha[-depth - 2] != hb[-depth - 2], "incorrect delay")
            check(len(a["trace"]) == 4, "expected two finished trips")
        else:
            check(
                ma == mb and len(ma) == (22 if kind == "nested" else 16),
                "mismatched path",
            )
            check(
                [t["position"] for t in ha] == [t["position"] for t in hb],
                "different walk",
            )


def build(folder, seed=1729, smoke=False):
    rng = Random(seed)
    used, prompts, frozen = exclusion()
    folder.mkdir(parents=True, exist_ok=False)
    counts = {}
    with (folder / "boards.jsonl").open("x") as boards:
        for split in SPLITS:
            plan = tasks(split, smoke)
            rng.shuffle(plan)
            attempts = Counter()
            with (folder / f"{split}.jsonl").open("x") as data:
                for kind, depth in plan:
                    for _ in range(5000):
                        attempts[kind] += 1
                        try:
                            pair = candidate(rng, kind, depth)
                        except Retry:
                            continue
                        ids = {layout_id(b[0]) for b in pair}
                        if used & ids or partition(ids) != (
                            "long" if split == "control" else split
                        ):
                            continue
                        inputs = list(examples(pair))
                        if any(
                            coords in frozen or text in prompts
                            for coords, text in inputs
                        ):
                            continue
                        rows = [record(text, kind, depth, split) for _, text in inputs]
                        check_pair(rows, kind, depth)
                        item = group(*rows)
                        used.update(ids)
                        prompts.update(t for _, t in inputs)
                        print(encode(item), file=data)
                        print(
                            encode(
                                {
                                    "pair_id": item["pair_id"],
                                    "split": split,
                                    "boards": pair,
                                }
                            ),
                            file=boards,
                        )
                        break
                    else:
                        raise RuntimeError(
                            f"Insufficient unique layouts for {split} {kind} {depth}"
                        )
            counts[split] = dict(attempts)
            print(split, len(plan) * 2, "rows", flush=True)
    manifest = {
        "seed": seed,
        "smoke": smoke,
        "attempts": counts,
        "tokenizer": digest(TOKENIZER),
        "files": {p.name: digest(p) for p in sorted(folder.glob("*.jsonl"))},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = audit(folder)
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify_files(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    check(
        manifest["tokenizer"] == digest(TOKENIZER) == TOKENIZER_SHA, "wrong tokenizer"
    )
    files = {p.name: digest(p) for p in sorted(folder.glob("*.jsonl"))}
    check(
        set(files) == {"boards.jsonl", *(s + ".jsonl" for s in SPLITS)}
        and files == manifest["files"],
        "corpus files changed",
    )
    return manifest


def audit(folder):
    """Replay every disk record, infer its answer from text, then verify all drop depths."""
    manifest = verify_files(folder)
    tok = Tokenizer.from_file(str(TOKENIZER))
    used, prompts, frozen = exclusion()
    initial = len(used)
    report = {"files": manifest["files"], "splits": {}}
    with (folder / "boards.jsonl").open() as boards:
        for split in SPLITS:
            counts, labels, widths = Counter(), Counter(), []
            seen_tasks = Counter()
            with (folder / f"{split}.jsonl").open() as f:
                for line in f:
                    item = json.loads(line)
                    meta = json.loads(next(boards))
                    pair = meta["boards"]
                    check(
                        meta["split"] == split
                        and meta["pair_id"] == item["pair_id"]
                        and len(pair) == 2,
                        "misaligned replay",
                    )
                    ids = {layout_id(data[0]) for data in pair}
                    check(not ids & used, "layout overlap")
                    check(
                        partition(ids) == ("long" if split == "control" else split),
                        "wrong layout split",
                    )
                    used.update(ids)
                    rows = sides(item)
                    kind, depth = rows[0]["template_id"], item["depth"]
                    seen_tasks[kind, depth] += 1
                    expected, sizes = [], []
                    for (coords, text), row in zip(
                        examples(pair, verify_route=True), rows, strict=True
                    ):
                        check(text == row["prompt"], "prompt disagrees with replay")
                        check(
                            coords not in frozen and text not in prompts,
                            "prompt overlap",
                        )
                        prompts.add(text)
                        expected.append(record(text, kind, depth, split))
                        counts[kind] += 1
                        labels[row["answer"]] += 1
                        tokens = tok.encode(text, add_special_tokens=False).ids
                        check(tok.decode(tokens) == text, "lossy tokenization")
                        answer = tok.encode(row["answer"], add_special_tokens=False).ids
                        check(
                            len(answer) == 1 and tok.decode(answer) == row["answer"],
                            "direction must be one token",
                        )
                        plen, all_drops = lengths(row, tok)
                        sizes.append((plen, *all_drops))
                        widths.append(all_drops[0])
                    check(
                        item == group(*expected), "label, trace or fingerprint mismatch"
                    )
                    check_pair(rows, kind, depth)
                    check(
                        all(abs(x - y) <= 2 for x, y in zip(*sizes, strict=True)),
                        "pair token lengths",
                    )
            check(
                seen_tasks == Counter(tasks(split, manifest["smoke"])), "wrong quotas"
            )
            report["splits"][split] = {
                "rows": len(widths),
                "by_kind": counts,
                "answers": labels,
                "full_tokens_with_eos": [min(widths), max(widths)],
            }
        check(not boards.read(), "extra boards")
    report["distinct_layouts"] = len(used) - initial
    return report


def load(folder, split):
    manifest = verify_files(folder)
    check(split in SPLITS, "unknown split")
    check(
        json.loads((folder / "audit.json").read_text())["files"] == manifest["files"],
        "audit required",
    )
    with (folder / f"{split}.jsonl").open() as f:
        return [json.loads(line) for line in f]
