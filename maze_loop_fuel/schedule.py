"""Matched 1,000-step continuation. Draw the same pairs in both maze arms."""

from collections import Counter
from dataclasses import dataclass
from random import Random

from tokenizers import Tokenizer

from models.trapdoor24.icot import (
    LoopFuelBatchSampler,
    _bucket_for_len,
    _sample_r_burrow,
)
from scripts.loop_fuel.schema import check, fingerprint, sides
from scripts.prepare_icot_data import render_icot_target

from . import TOKENIZER
from .corpus import load

STEPS, FULL_END, DROP_END = 1000, 250, 750
SEED = 20261225


@dataclass
class Step:
    index: int
    r: int
    slot: int | None
    items: list


def direct(items):
    return [(p, tr, a, len(tr)) for p, tr, a, _ in items]


def widths(tok, items):
    """Actual nonpad input tokens (including answer, excluding shifted EOS)."""
    return [
        sum(
            len(tok.encode(s, add_special_tokens=False).ids)
            for s in (p, *render_icot_target(tr, a, d))
            if s
        )
        for p, tr, a, d in items
    ]


def schedule(folder, tok, *, is_mantis=False):
    groups = load(folder, "train")
    check(
        len(groups) == 6000 and all(len(sides(g)) == 2 for g in groups),
        "need a full 6000-pair build",
    )
    # One bucket cursor avoids wraparound in undersized buckets. Re-bucket
    # each actual batch after choosing the paired drop count.
    sampler = LoopFuelBatchSampler(
        groups, tok, buckets=(512,), seed=SEED + 101, balance_mode="row"
    )
    check(not sampler.rejected_count, "invalid maze groups")
    depths = Random(SEED + 77)
    anchors = set(Random(SEED + 122).sample(range(1500), 150))
    tail = 0
    for step in range(STEPS):
        r = _sample_r_burrow(
            step, FULL_END, DROP_END, depths, allow_r20=True, is_mantis=is_mantis
        )
        # One of every five logical batches is the intervention. It rotates
        # between slots so the position cannot identify the arm.
        slot = next((j for j in range(3) if (step * 3 + j) % 5 == 2), None)
        items = []
        if slot is not None:
            items, _, _, _ = sampler.sample_microbatch(20, step, FULL_END, DROP_END)
            if step >= DROP_END:
                items = [
                    (p, tr, a, len(tr) - int(tail + i // 2 in anchors))
                    for i, (p, tr, a, _) in enumerate(items)
                ]
                tail += len(items) // 2
        yield Step(step, r, slot, items)
    check(tail == 1500, "anchor accounting")


def dry_run(folder):
    tok = Tokenizer.from_file(str(TOKENIZER))
    phases = {p: Counter() for p in ("full", "progressive", "tail")}
    seen = set()
    order = []
    tokens = Counter()
    for step in schedule(folder, tok):
        order.append([step.r, step.slot, [(p, d) for p, _, _, d in step.items]])
        if not step.items:
            continue
        check(len(step.items) == 20, "short maze batch")
        counts = phases[
            "full"
            if step.index < FULL_END
            else "progressive"
            if step.index < DROP_END
            else "tail"
        ]
        for i, (p, tr, _, d) in enumerate(step.items):
            check(
                p not in seen and d == step.items[i ^ 1][-1],
                "duplicate or mismatched drop",
            )
            seen.add(p)
            counts["direct" if d == len(tr) else "full" if d == 0 else "partial"] += 1
        for arm, items in (("direct", direct(step.items)), ("drop", step.items)):
            lengths = widths(tok, items)
            check(max(lengths) <= 512, "oversize maze")
            tokens[arm] += sum(lengths)
            tokens[arm + "_padded"] += len(items) * _bucket_for_len(max(lengths) + 1)
    check(len(seen) == 12000 and phases["tail"]["direct"] == 2700, "wrong exposure")
    return {
        "steps": STEPS,
        "shared_rows": 48000,
        "replacement_rows": len(seen),
        "schedule_id": fingerprint(order),
        "maze_input_tokens": tokens,
        "drop_arm": phases,
    }
