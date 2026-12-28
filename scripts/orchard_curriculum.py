"""Two Orchards SFT pilot. Keep matched public scenarios and all branches together."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path
from random import Random

from arcade.benchmark.build import SOURCE
from arcade.benchmark.suite import CHECKSUM, cases
from arcade.chance import action_values, catalog, outcomes, scenario
from scripts.loop_fuel.schema import (
    ROOT,
    TOKENIZER_SHA,
    check,
    digest,
    encode,
    fingerprint,
)

VERSION = "orchard_pairs_v1"
OUT = ROOT / "data/loop_fuel" / VERSION
CATALOG = ROOT / "arcade/outputs/chance-v1.json"
SEED = 20261228
# The number of families per stratum. Dev and confirmation have extra coverage.
QUOTAS = {"train": 50, "dev": 25, "test": 25}
# Pair opposite openings while including hits and misses that need the same action.
STRATA = ((0, 3), (0, 4), (1, 3), (2, 3))


def blocked(path=CATALOG):
    check(digest(path) == SOURCE["chance"], "wrong chance catalog")
    used = catalog.reserved("orchard")
    for r in catalog.load(path):
        if r["game"] == "orchard":
            used.add(catalog.family(scenario("orchard", r["difficulty"], r["seed"])))
    for split in ("dev", "test"):
        for r in cases(split, "orchard"):
            state = scenario("orchard", r["tier"], r["params"]["seed"])
            check(catalog.family(state) in used, "unprotected Arcade case")
    return used


def band(s):
    """Order the boundaries after a miss, before any evidence, at opening, after a hit."""
    hit = s.rich**2 + (1 - s.rich) ** 2
    bounds = (1 - hit, Q(1, 2), (1 + hit) / 3, hit)
    ratio = Q(s.safe, s.prize)
    return None if ratio in bounds else sum(ratio > b for b in bounds)


def decisions(s):
    """Cross-check planning by hand for all reachable nonterminal states."""
    check(s.days == 2 and not s.travel, "expected a two-day harvest")
    ((_, familiar),) = outcomes(s, "F")
    (_, hit), (_, miss) = outcomes(s, "U")
    a, b = s.safe, s.prize
    prior = Q(b, 2)
    after_hit = b * (s.rich**2 + (1 - s.rich) ** 2)
    after_miss = b - after_hit
    expected = {
        "open": (
            s,
            a + max(a, prior),
            prior + Q(max(a, after_hit) + max(a, after_miss), 2),
        ),
        "familiar": (familiar, 2 * a, a + prior),
        "hit": (hit, b + a, b + after_hit),
        "miss": (miss, a, after_miss),
    }
    for branch, (state, f, u) in expected.items():
        check(action_values(state) == {"F": f, "U": u}, "solver mismatch")
        check(f != u and state.actions == "FU", "tied or forced decision")
        yield {
            "branch": branch,
            "text": state.prompt(),
            "actions": state.actions,
            "label": "F" if f > u else "U",
        }


def select(used, rng):
    bins = defaultdict(lambda: defaultdict(dict))
    for seed in range(10000, 90000):
        s = scenario("orchard", 2, seed)
        if s.days != 2 or catalog.family(s) in used:
            continue
        side = band(s)
        if side is not None:
            bins[s.prize, s.rich][side].setdefault(s.safe, seed)
    taken = set()
    for low, high in STRATA:
        pairs = []
        keys = list(bins)
        rng.shuffle(keys)
        for key in keys:
            if key in taken:
                continue
            seeds = []
            for level in (low, high):
                options = list(bins[key][level].values())
                rng.shuffle(options)
                for seed in options:
                    if catalog.family(scenario("orchard", 2, seed)) not in used:
                        seeds.append(seed)
                        break
            if len(seeds) != 2:
                continue
            taken.add(key)
            rng.shuffle(seeds)
            used.update(catalog.family(scenario("orchard", 2, n)) for n in seeds)
            pairs.append(seeds)
            if len(pairs) == sum(QUOTAS.values()):
                break
        check(len(pairs) == sum(QUOTAS.values()), "insufficient distinct pairs")
        for split, count in QUOTAS.items():
            for _ in range(count):
                yield split, pairs.pop()


def make(path=CATALOG):
    rng = Random(SEED)
    used = blocked(path)
    n = len(used)
    splits = {key: [] for key in QUOTAS}
    prompts = set()
    for split, seeds in select(used, rng):
        states = [scenario("orchard", 2, seed) for seed in seeds]
        rows = [list(decisions(s)) for s in states]
        check(rows[0][0]["label"] != rows[1][0]["label"], "unchanged opening")
        for side in rows:
            for r in side:
                check(r["text"] not in prompts, "repeated observation")
                prompts.add(r["text"])
        splits[split].append(
            {
                "family": fingerprint(sorted(seeds)),
                "scenario_seeds": seeds,
                "sides": rows,
            }
        )
    check(len(used) == n + 2 * sum(map(len, splits.values())), "reused catalog key")
    for groups in splits.values():
        rng.shuffle(groups)
    return splits, n


def action_loss(policy, rows):
    """One restricted-key loss per decision at the live Arcade action position."""
    import torch

    check(
        rows and all(r["actions"] == "FU" and r["label"] in ("F", "U") for r in rows),
        "invalid orchard batch",
    )
    prompts = [policy._prompt(r["text"]) for r in rows]
    choices = [[policy.tokens[k] for k in r["actions"]] for r in rows]
    logits = policy.choice_logits(prompts, choices)
    targets = torch.tensor(
        [r["actions"].index(r["label"]) for r in rows], device=logits.device
    )
    return torch.nn.functional.cross_entropy(logits, targets)


def release(out, build=False, source=CATALOG):
    from scripts.loop_fuel.overlap import tokenizer
    from shared.posttrain.format import render_prefix

    if build:
        check(not out.exists(), "existing orchard release")
    tok = tokenizer()
    groups, excluded = make(source)
    data = {
        "version": VERSION,
        "seed": SEED,
        "stage": "sft_v1",
        "suite": "arcade_chance_v1",
        "source": "Hula chance-v1 generator, Two Orchards tier 2, two days",
        "catalog": SOURCE["chance"],
        "arcade": CHECKSUM,
        "excluded_families": excluded,
        "generator_sha256": digest(Path(__file__)),
        "renderer_sha256": digest(Path(render_prefix.__code__.co_filename)),
        "verifier_sha256": digest(Path(action_values.__code__.co_filename)),
        "tokenizer_sha256": TOKENIZER_SHA,
        "splits": {},
        "files": {},
    }
    if build:
        out.mkdir(parents=True, exist_ok=False)
    for split, families in groups.items():
        counts = Counter()
        branches = defaultdict(Counter)
        response = Counter()
        for g in families:
            for rows in g["sides"]:
                response[
                    "switch" if rows[2]["label"] != rows[3]["label"] else "stay"
                ] += 1
                for r in rows:
                    counts[r["label"]] += 1
                    branches[r["branch"]][r["label"]] += 1
                    prefix = render_prefix([{"role": "user", "content": r["text"]}])
                    ids = tok.encode(prefix, add_special_tokens=False).ids
                    check(len(ids) < 2048 and tok.decode(ids) == prefix, "bad prompt")
        check(counts["F"] == counts["U"] == 4 * len(families), "imbalanced keys")
        data["splits"][split] = {
            "families": len(families),
            "decisions": sum(counts.values()),
            "labels": dict(counts),
            "branches": dict(branches),
            "after_U": dict(response),
        }
        path = out / f"{split}.jsonl"
        expected = "".join(encode(g) + "\n" for g in families).encode()
        if build:
            with path.open("xb") as f:
                f.write(expected)
        check(path.read_bytes() == expected, "changed orchard data")
        data["files"][path.name] = digest(path)
    manifest = out / "manifest.json"
    if build:
        with manifest.open("x") as f:
            f.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
    check(json.loads(manifest.read_text()) == data, "changed orchard manifest")
    return digest(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "audit"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    args = parser.parse_args()
    print(release(args.out, args.command == "build", args.catalog))
