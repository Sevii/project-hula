"""A frozen-policy probe on training families only. No optimizer is constructed."""

import json
from random import Random
from statistics import mean
from time import monotonic

import torch

from maze_loop_fuel import TOKENIZER_SHA
from maze_loop_fuel.rl.train import load
from scripts.loop_fuel.schema import digest

from ..expedition import world_count
from . import manifest
from .policy import DirectPolicy


def schedule(entries, tier, groups, seed):
    deck = [e for e in entries if e.split == "train" and e.tier == tier]
    if not deck:
        raise ValueError("No training families in tier")
    order = Random(f"schedule:{seed}:{tier}")
    for index in range(groups):
        if index % len(deck) == 0:
            order.shuffle(deck)
        entry = deck[index % len(deck)]
        world = Random(f"world:{seed}:{tier}:{index}").randrange(
            world_count(entry.island)
        )
        draw = Random(f"policy:{seed}:{tier}:{index}").getrandbits(63)
        yield entry, world, draw


def group_report(entry, draw, paths):
    return {
        "tier": entry.tier,
        "family": entry.family,
        "sample_seed": draw,
        "episodes": [p.record for p in paths],
        "entropy": [
            x
            for p in paths
            for d, x in zip(p.decisions, p.entropy, strict=True)
            if len(d.choices) > 1
        ],
        "prompt_tokens": sum(len(d.prompt_ids) for p in paths for d in p.decisions),
    }


def summarize(rows, elapsed):
    records = [record for row in rows for record in row["episodes"]]
    entropies = [x for row in rows for x in row["entropy"]]
    varied = sum(len({r["score"] for r in row["episodes"]}) > 1 for row in rows)
    return {
        "groups": len(rows),
        "varied_groups": varied,
        "variation_rate": varied / len(rows),
        "families": len({row["family"] for row in rows}),
        "episodes": len(records),
        "home_rate": mean(r["status"] == "home" for r in records),
        "positive_rate": mean(r["score"] > 0 for r in records),
        "mean_score": mean(r["score"] for r in records),
        "forecast_rate": mean("F" in r["moves"] for r in records),
        "mean_entropy_nats": mean(entropies) if entropies else None,
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "seconds": elapsed,
        "episodes_per_second": len(records) / elapsed,
    }


def run(args):
    checksum, entries = manifest.load(args.manifest)
    torch.set_num_threads(args.threads)
    model, tok, state = load(args.ckpt, "cpu", "torch")
    del state
    policy = DirectPolicy(model, tok, brief=args.brief)
    config = {
        "manifest": checksum,
        "tokenizer": TOKENIZER_SHA,
        "parent": digest(args.ckpt),
        "arch": model.ARCH,
        "settings": policy.kw,
        "device": "cpu",
        "temperature": policy.temperature,
        "seed": args.seed,
        "brief": args.brief,
        "samples": args.samples,
        "groups": args.groups,
        "tiers": args.tiers,
        "threads": args.threads,
    }
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    results = {}
    with (args.out / "rollouts.jsonl").open("x") as log:
        for tier in args.tiers:
            started = monotonic()
            rows = []
            for entry, world, draw in schedule(entries, tier, args.groups, args.seed):
                paths = policy.group(entry.island, world, args.samples, seed=draw)
                row = group_report(entry, draw, paths)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                rows.append(row)
            results[tier] = summarize(rows, monotonic() - started)
            print(
                f"Tier {tier}: {results[tier]['varied_groups']}/{args.groups} groups varied",
                flush=True,
            )
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
