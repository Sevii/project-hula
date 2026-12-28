"""Paired changes, resampling independent scenarios within each game and tier."""

from collections import defaultdict
from random import Random
from statistics import mean

from .runner import verify


def paired(before, after):
    if any(before[k] != after[k] for k in ("version", "suite", "split", "game")):
        raise ValueError("Different rosters or splits cannot be compared")
    verify(before)
    verify(after)
    by_tier = defaultdict(list)
    deltas = []
    for a, b in zip(before["results"], after["results"], strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Unmatched cases")
        delta = b["score"] - a["score"]
        by_tier[a["game"], a["tier"]].append(delta)
        deltas.append(delta)
    change = after["summary"]["score"] - before["summary"]["score"]
    interval = None
    if all(len(v) > 1 for v in by_tier.values()):
        # Every game has the same five tiers. A short tier gets equal weight.
        rng = Random(1729)
        samples = sorted(
            sum(sum(rng.choices(v, k=len(v))) / len(v) for v in by_tier.values())
            / len(by_tier)
            for _ in range(4000)
        )
        interval = [samples[100], samples[-101]]
    by_game = defaultdict(list)
    for (game, _), values in by_tier.items():
        by_game[game].append(mean(values))
    return {
        "split": before["split"],
        "cases": len(deltas),
        "before": before["summary"]["score"],
        "after": after["summary"]["score"],
        "delta_points": change,
        "paired_ci95": interval,
        "improved": sum(d > 0 for d in deltas),
        "declined": sum(d < 0 for d in deltas),
        "unchanged": deltas.count(0),
        "game_deltas": {game: mean(values) for game, values in by_game.items()},
    }
