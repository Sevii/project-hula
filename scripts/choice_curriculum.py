"""Construct two matched, immutable choices_v1 SFT arms from the original M5 rows."""

import argparse
import json
import re
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path
from random import Random

from arcade.benchmark.suite import CHECKSUM, cases
from scripts.build_m5_sft_mix import MC_ITEMS, NAMES
from scripts.loop_fuel.constraints import DOMAINS
from scripts.loop_fuel.overlap import EVAL, Exclusions, normalize, strings, tokenizer
from scripts.loop_fuel.schema import (
    ROOT,
    TOKENIZER_SHA,
    check,
    digest,
    encode,
    fingerprint,
)

VERSION = "choices_v1"
SEED = 20261228
SOURCE = ROOT / "data/loop_fuel/m5_sft_v1/sft_train.jsonl"
ORIGINAL = "fd7595197743c19d5404099b450666b957b466a35a2ff3b4d632f067a8f7eb45"
CONTEXT = "4ca9d413c7826db21f2ce9efe1ac65bc5ffa1069b6dede3ea1c33fb71869967a"
OUT = SOURCE.parent.parent / VERSION
TASKS = ("mc_order", "mc_tracking")
TRACKING_NAMES = (
    *NAMES,
    "Alice",
    "Bruno",
    "Clio",
    "Dina",
    "Emil",
    "Faye",
    "Gus",
    "Heidi",
)
ARMS = ("independent", "paired")
ORDERS = tuple("".join(p) for p in permutations("ABC"))
CYCLIC = ("ABC", "BCA", "CAB")


def protected(tok):
    exc = Exclusions().load(tok)
    check(exc.complete, "incomplete evaluation index")
    context = EVAL / "context_v1/trial/cases.jsonl"
    exc.pin(context, CONTEXT)
    with context.open() as f:
        for line in f:
            for text in strings(json.loads(line), tok):
                exc.add(text)
    for split in ("dev", "test"):
        for item in cases(split):
            for text in strings(item, tok):
                exc.add(text)
    return exc


def puzzle(rng, task, triple, level):
    """Make one decisive edit, preserving the question and option set."""
    people = rng.sample(triple, 3)
    if task == "mc_order":
        _, template, labels = DOMAINS[level // 3]
        rank = level % 3
        # Reverse a single adjacent comparison including the requested rank.
        flip = rng.choice([j for j in (0, 1) if rank in (j, j + 1)])
        edges = list(combinations(people, 2))
        rng.shuffle(edges)
        altered = [
            (b, a) if a == people[flip] and b == people[flip + 1] else (a, b)
            for a, b in edges
        ]

        def solve(edges):
            candidates = [
                p
                for p in permutations(people)
                if all(p.index(x) < p.index(y) for x, y in edges)
            ]
            check(len(candidates) == 1, "ambiguous order")
            return candidates[0][rank]

        def question(edges):
            sentences = [template.format(x=f"the {x}", y=f"the {y}") for x, y in edges]
            return (
                ". ".join(sentences)
                + ". Which is "
                + labels[rank if rank < 2 else -1]
                + "?"
            )

        options = people
        base, change = question(edges), question(altered)
        answer, alt = solve(edges), solve(altered)
        check(
            answer == people[rank] and alt == people[2 * flip + 1 - rank],
            "bad ordering solution",
        )
    else:
        options = rng.sample(MC_ITEMS, 3)
        initial = dict(zip(people, options, strict=True))
        swaps = [tuple(rng.sample(people, 2)) for _ in range(level)]
        index = rng.randrange(level)
        a, b = swaps[index]
        c = next(x for x in people if x not in (a, b))
        altered = swaps.copy()
        altered[index] = (a, c)
        who = rng.choice(people)

        def solve(exchanges):
            current = initial.copy()
            for x, y in exchanges:
                current[x], current[y] = current[y], current[x]
            # Independent check by following the queried item backwards.
            owner = who
            for x, y in reversed(exchanges):
                owner = {x: y, y: x}.get(owner, owner)
            check(initial[owner] == current[who], "bad swap solution")
            return current[who]

        def question(exchanges):
            state = " ".join(f"{x} has {obj}." for x, obj in initial.items())
            moves = " ".join(f"{x} and {y} swap." for x, y in exchanges)
            return f"{state} {moves} At the end, what does {who} have?"

        base, change = question(swaps), question(altered)
        answer, alt = solve(swaps), solve(altered)
    check(answer != alt, "edit failed to change correct object")
    options = rng.sample(options, 3)
    return {
        "task": task,
        "level": level,
        "family": fingerprint([task, sorted(triple)]),
        "options": options,
        "facts": {"base": [base, answer], "change": [change, alt]},
    }


def render(family, variant, order, labels="ABC", *, options_only=False):
    question, winner = family["facts"]["base" if variant == "irrelevant" else variant]
    room = 2 if variant == "irrelevant" else 1
    stem = f"Q: Room {room}. {question}"
    if order is None:
        return stem + "\nA:", " " + winner
    items = [family["options"]["ABC".index(k)] for k in order]
    choices = "\n".join(
        f"({letter}) {obj}" for letter, obj in zip(labels, items, strict=True)
    )
    prompt = ("" if options_only else stem + "\n") + "Options:\n" + choices + "\nA:"
    return prompt, f" ({labels[items.index(winner)]})"


def deck(rng, task, split, original):
    """Assign triples before creating clues, variants or permutations."""
    vocab = TRACKING_NAMES if task == "mc_tracking" else MC_ITEMS
    reserved = set()
    for r in original:
        if r["category"] != task:
            continue
        words = set(re.findall("[a-zA-Z]+", r["prompt"]))
        reserved.update(combinations(sorted(words.intersection(vocab)), 3))
    triples = []
    for items in combinations(sorted(vocab), 3):
        slot = int(fingerprint([task, items])[:8], 16) % 10
        key = "dev" if slot == 0 else "test" if slot == 1 else "train"
        if split == key and items not in reserved:
            triples.append(items)
    rng.shuffle(triples)
    return triples


def make(rng, source, exc, n=100):
    pools = {arm: {task: [] for task in TASKS} for arm in ARMS}
    held = {"dev": [], "test": []}
    index = []
    rejected = Counter()
    seen = {normalize(r["prompt"]) for r in source}
    for task in TASKS:
        for split in ("dev", "test", "train"):
            available = deck(rng, task, split, source)

            def draw(level, task=task, available=available, split=split):
                while available:
                    family = puzzle(rng, task, available.pop(), level)
                    views = [
                        render(family, v, o)[0]
                        for v in ("base", "change", "irrelevant")
                        for o in ORDERS
                    ]
                    if any(normalize(q) in seen or exc.overlaps(q) for q in views):
                        rejected[task] += 1
                        continue
                    seen.update(map(normalize, views))
                    return family
                raise ValueError(f"exhausted {split} {task} triples")

            for i in range(n):
                level = i % (3 * len(DOMAINS)) if task == "mc_order" else i % 4 + 1
                family = draw(level)
                if split != "train":
                    held[split].append(family)
                    continue
                for variant in ("base", "change"):
                    for order in CYCLIC:
                        q, c = render(family, variant, order)
                        # Match level and answer letter while using six unrelated families.
                        independent = draw(level)
                        options = [
                            o for o in ORDERS if render(independent, "base", o)[1] == c
                        ]
                        q2, c2 = render(independent, "base", rng.choice(options))
                        check(c == c2, "unmatched choice label")
                        for arm, prompt, source_family in (
                            ("paired", q, family),
                            ("independent", q2, independent),
                        ):
                            pools[arm][task].append(
                                {"category": task, "prompt": prompt, "completion": c}
                            )
                            index.append(
                                {
                                    "arm": arm,
                                    "family": source_family["family"],
                                    "level": level,
                                    "task": task,
                                    "prompt_id": fingerprint(prompt),
                                }
                            )
    # Shuffle the two replacements in lockstep before inserting in the existing slots.
    for task in TASKS:
        perm = rng.sample(range(6 * n), 6 * n)
        for arm in ARMS:
            pool = pools[arm][task]
            pools[arm][task] = [pool[i] for i in perm]
    return pools, held, index, dict(rejected)


def merge(lines, pools):
    output = []
    remaining = {k: iter(v) for k, v in pools.items()}
    for line in lines:
        task = json.loads(line)["category"]
        output.append(encode(next(remaining[task])) + "\n" if task in TASKS else line)
    check(all(next(it, None) is None for it in remaining.values()), "unused choices")
    return "".join(output)


def release(out, build=False):
    tok = tokenizer()
    check(digest(SOURCE) == ORIGINAL, "unexpected M5 training source")
    lines = SOURCE.read_text().splitlines(keepends=True)
    source = [json.loads(line) for line in lines]
    check(len(source) == 6600, "wrong M5 size")
    exc = protected(tok)
    pools, held, index, rejected = make(Random(SEED), source, exc)
    counts = Counter(x["family"] for x in index)
    check(Counter(counts.values()) == {1: 1200, 6: 200}, "incorrect training families")
    all_ids = set(counts)
    for families in held.values():
        ids = {q["family"] for q in families}
        check(len(ids) == 200 and ids.isdisjoint(all_ids), "family overlap")
        all_ids.update(ids)
    files = {
        s + ".jsonl": "".join(encode(r) + "\n" for r in rows)
        for s, rows in {**held, "training_index": index}.items()
    }
    stats = {}
    for arm in ARMS:
        stats[arm] = {}
        for task in TASKS:
            labels = Counter(r["completion"] for r in pools[arm][task])
            check(labels == {f" ({c})": 200 for c in "ABC"}, "skewed labels")
            stats[arm][task] = dict(labels)
        text = merge(lines, pools[arm])
        rows = [json.loads(line) for line in text.splitlines()]
        check(
            len({normalize(r["prompt"]) for r in rows if r["category"] in TASKS})
            == 1200,
            "duplicate choice",
        )
        for r in rows:
            check(
                sum(
                    len(tok.encode(r[k], add_special_tokens=False).ids)
                    for k in ("prompt", "completion")
                )
                <= 512,
                "row would be dropped",
            )
        files[arm + ".jsonl"] = text
    if build:
        out.mkdir(parents=True, exist_ok=False)
    for name, text in files.items():
        path = out / name
        if build:
            with path.open("x") as f:
                f.write(text)
        check(path.read_text() == text, "changed " + name)
    manifest = {
        "version": VERSION,
        "seed": SEED,
        "source_sha256": ORIGINAL,
        "generator_sha256": digest(Path(__file__)),
        "tokenizer_sha256": TOKENIZER_SHA,
        "excluded": exc.sources,
        "arcade_checksum": CHECKSUM,
        "families_per_task": {
            "paired": 100,
            "independent": 600,
            "dev": 100,
            "test": 100,
        },
        "preserved_rows": 5400,
        "rows_per_arm": 6600,
        "labels": stats,
        "rejected": rejected,
        "files": {n: digest(out / n) for n in files},
    }
    if build:
        with (out / "manifest.json").open("x") as f:
            f.write(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    check(
        json.loads((out / "manifest.json").read_text()) == manifest,
        "wrong choice manifest",
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "audit"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    record = release(args.out, build=args.command == "build")
    print(record["labels"], digest(args.out / "manifest.json"))
