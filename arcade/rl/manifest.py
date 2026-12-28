"""Deterministic Expedition splits. Never sample private worlds during generation."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import monotonic

from ..expedition import (
    ISLANDS,
    Expedition,
    Scenario,
    evaluate,
    opening_values,
    optimal,
)
from .islands import TIERS, check_route, family, generate, route_island, symmetries

VERSION = "expedition-islands-v1"
ROUTE_VERSION = "expedition-routes-v1"
# Tiny has very few distinct geometries after reflection and rotation.
PILOT = {
    "train": (8, 112, 136, 0, 0),
    "val": (2, 30, 32, 0, 0),
    "test": (4, 60, 64, 0, 0),
    "transfer": (0, 0, 0, 32, 32),
}
ROUTES = {
    "train": (0, 64, 96, 0, 0),
    "val": (0, 24, 24, 0, 0),
    "test": (0, 32, 32, 0, 0),
    "transfer": (0, 0, 0, 16, 16),
}
RESERVED = {family(rows) for _, rows in ISLANDS.values()}
STATE_LIMIT = 12000


@dataclass(frozen=True)
class Entry:
    split: str
    tier: int
    family: str
    island: Scenario
    twin: Scenario | None = None


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _solve(island):
    q, states = opening_values(Expedition(island, 0).start, limit=STATE_LIMIT)
    best = max(q.values())
    actions = "".join(a for a in q if q[a] == best)
    return {
        "q": q,
        "best": actions,
        "gap": best - sorted(q.values())[-2],
        "forecast_delta": q["F"] - max(v for a, v in q.items() if a != "F"),
        "states": states,
    }


def _twin(island, rng):
    """Change exactly one visible value, keeping the same hidden event indexing."""
    rows = list(island.rows)
    y, x = rng.choice(
        [(y, x) for y, row in enumerate(rows) for x, c in enumerate(row) if c.isdigit()]
    )
    old = rows[y][x]
    rows[y] = rows[y][:x] + ("9" if int(old) < 5 else "1") + rows[y][x + 1 :]
    return Scenario(tuple(rows), island.ticks)


def _balance(island, solution, counts):
    """Rotate unique movement answers toward the least represented direction."""
    best = solution["best"]
    if len(best) != 1 or best == "F":
        return island, solution
    compass = "NESW"
    turns = min(range(4), key=lambda k: counts[compass[(compass.index(best) + k) % 4]])
    if not turns:
        return island, solution
    rows = list(symmetries(island.rows))[turns * 2]
    rotated = Scenario(rows, island.ticks)
    return rotated, _solve(rotated)


def build(seed=1729, counts=None, *, routes_from=None):
    """Freeze each geometry once. Keep analysis separate from the training file."""
    routes = routes_from is not None
    version = ROUTE_VERSION if routes else VERSION
    if counts is None:
        counts = ROUTES if routes else PILOT
    rng = Random(f"{version}:{seed}")
    used = RESERVED.copy()
    if routes:
        if routes_from["version"] != VERSION:
            raise ValueError("Expected the original island manifest")
        excluded = sorted(e.family for e in audit(routes_from))
        used.update(excluded)
    entries, labels = [], []
    rejected = Counter()
    for tier in TIERS:
        splits = [
            split for split, sizes in counts.items() for _ in range(sizes[tier - 1])
        ]
        rng.shuffle(splits)
        openings = {split: Counter() for split in counts}
        for split in splits:
            for _ in range(5000):
                layout_seed = rng.getrandbits(64)
                island = generate(tier, layout_seed)
                key = family(island.rows)
                if key in used:
                    rejected["reserved_or_duplicate"] += 1
                    continue
                if routes:
                    island = route_island(island, rng)
                    if island is None:
                        rejected["no_alternative"] += 1
                        continue
                try:
                    solution = _solve(island)
                    if (
                        len(solution["best"]) == len(solution["q"])
                        or max(solution["q"].values()) <= 0
                    ):
                        rejected["trivial"] += 1
                        continue
                    island, solution = _balance(island, solution, openings[split])
                except OverflowError:
                    rejected["state_budget"] += 1
                    continue
                break
            else:
                raise ValueError(f"Exhausted distinct tier {tier} layouts")
            used.add(key)
            openings[split][solution["best"]] += 1
            analysis = {"family": key, "layout_seed": layout_seed, **solution}
            twin = None
            if tier <= 3 and len(solution["best"]) == 1:
                other = _twin(island, rng)
                try:
                    alt = _solve(other)
                except OverflowError:
                    rejected["twin_budget"] += 1
                else:
                    if len(alt["best"]) == 1:
                        twin = other
                        analysis["twin"] = alt
                        analysis["kind"] = (
                            "control" if alt["best"] == solution["best"] else "flip"
                        )
            labels.append(analysis)
            entries.append(Entry(split, tier, key, island, twin))
    data = {
        "version": version,
        "seed": seed,
        "counts": counts,
        "state_limit": STATE_LIMIT,
        "entries": [asdict(row) for row in entries],
    }
    if routes:
        data.update(excluded_families=excluded, prior_sha256=routes_from["sha256"])
    manifest = {"sha256": digest(data), **data}
    audit(manifest)
    return manifest, {
        "sha256": manifest["sha256"],
        "rejections": dict(rejected),
        "labels": labels,
    }


def _island(data):
    return Scenario(tuple(data["rows"]), data["ticks"])


def audit(manifest):
    """Check split sizes, canonical topology and pairs before consuming any data."""
    data = dict(manifest)
    if data.pop("sha256") != digest(data) or data["version"] not in (
        VERSION,
        ROUTE_VERSION,
    ):
        raise ValueError("Manifest checksum or version mismatch")
    seen = RESERVED.copy()
    routes = data["version"] == ROUTE_VERSION
    if routes:
        seen.update(data["excluded_families"])
    entries = []
    counts = Counter()
    for row in data["entries"]:
        island = _island(row["island"])
        tier, split = row["tier"], row["split"]
        key = family(island.rows)
        if key != row["family"] or key in seen:
            raise ValueError("Duplicate, reserved or mislabeled family")
        if routes:
            check_route(island)
        seen.add(key)
        if (
            tier != len(island.rows) - 2
            or not TIERS[tier][0] <= island.ticks <= TIERS[tier][1]
            or split not in PILOT
            or (tier > 3) != (split == "transfer")
        ):
            raise ValueError("Invalid tier or split")
        twin = _island(row["twin"]) if row["twin"] is not None else None
        if twin:
            changes = [
                (a, b)
                for a, b in zip("".join(island.rows), "".join(twin.rows), strict=True)
                if a != b
            ]
            if (
                family(twin.rows) != key
                or twin.ticks != island.ticks
                or len(changes) != 1
                or not all(c.isdigit() for c in changes[0])
            ):
                raise ValueError("Invalid twin")
        entries.append(Entry(split, tier, key, island, twin))
        counts[split, tier] += 1
    expected = Counter(
        {
            (split, i): n
            for split, sizes in data["counts"].items()
            for i, n in enumerate(sizes, 1)
        }
    )
    if not entries or counts != expected:
        raise ValueError("Split counts differ from recipe")
    return entries


def load(path: Path, *, against=None):
    manifest = json.loads(path.read_text())
    if against is not None:
        checksum, prior = load(against)
        if manifest.get("prior_sha256") != checksum or manifest.get(
            "excluded_families"
        ) != sorted(e.family for e in prior):
            raise ValueError("Wrong prior manifest or incomplete family exclusion")
    return manifest["sha256"], audit(manifest)


def verify_solutions(entries):
    """Compare public lookahead with actual trips over every possible private draw."""
    for tier in TIERS:
        started = monotonic()
        maps = worlds = peak = 0
        for entry in entries:
            if entry.tier != tier:
                continue
            for island in (entry.island, entry.twin):
                if island is None:
                    continue
                analysis = _solve(island)
                report = evaluate(optimal, island)
                if report["regret"] or report["mean_score"] != max(
                    analysis["q"].values()
                ):
                    raise ValueError(f"Solver disagreement for {entry.family}")
                peak = max(peak, analysis["states"])
                worlds += report["worlds"]
                maps += 1
        if maps:
            yield {
                "tier": tier,
                "islands": maps,
                "worlds": worlds,
                "peak_cached_states": peak,
                "seconds": round(monotonic() - started, 2),
            }
