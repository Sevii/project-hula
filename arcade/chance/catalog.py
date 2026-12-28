"""Export reproducible chance scenarios with no private world or teacher labels."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from random import Random

from . import NAMES, action_values, scenario
from .harvest import Lantern, Orchard
from .information import Beacon, Scout
from .routes import Ferry, Towers

COUNTS = (200, 500, 1000, 500, 300)
VERSION = "chance-catalog-v1"


def family(s):
    """Keep close variants together, including the examples in the offline player."""
    if isinstance(s, Orchard):
        return Fraction(s.safe, s.prize), s.rich, s.travel
    if isinstance(s, Lantern):
        return s.bags, s.haul, s.vault, s.shield
    if isinstance(s, Ferry):
        return s.legs, s.weather, s.fuel
    if isinstance(s, Beacon):
        return min(s.east, 1 - s.east), s.accuracy, s.cost, s.drift
    if isinstance(s, Scout):
        return min(s.red, 1 - s.red), s.prize, s.accuracy, s.scans, s.remaining
    if isinstance(s, Towers):
        return s.grids, s.links, s.remote
    raise TypeError("Expected a chance scenario")


def reserved(game):
    return {family(scenario(game, d, i)) for d in range(1, 6) for i in (0, 1)}


def generate(game, counts=COUNTS):
    """Return (entry, best first action) pairs. Exclude ties and reused families."""
    seen = reserved(game)
    for d, total in enumerate(counts, 1):
        if total % 10 or total < 0:
            raise ValueError("Each tier needs a multiple of ten scenarios")
        splits = ["train"] * (8 * total // 10) + ["val", "test"] * (total // 10)
        Random(f"chance-splits-v1:{game}:{d}").shuffle(splits)
        for seed in range(2, 100002):
            if not splits:
                break
            state = scenario(game, d, seed)
            key = family(state)
            if key in seen:
                continue
            q = action_values(state)
            best = max(q, key=q.get)
            if list(q.values()).count(q[best]) != 1:
                continue
            seen.add(key)
            yield (
                {
                    "game": game,
                    "difficulty": d,
                    "seed": seed,
                    "split": splits.pop(),
                },
                best,
            )
        if splits:
            raise RuntimeError(f"Too few distinct {game} scenarios in tier {d}")


def load(path, counts=COUNTS):
    """Verify the public inputs, split sizes and family exclusions without solving."""
    data = json.loads(Path(path).read_text())
    if data.get("version") != VERSION or not isinstance(data.get("entries"), list):
        raise ValueError("Unknown chance catalog")
    expected = {
        (game, d, split): total * parts // 10
        for game in NAMES
        for d, total in enumerate(counts, 1)
        for split, parts in (("train", 8), ("val", 1), ("test", 1))
        if total
    }
    seen = {game: reserved(game) for game in NAMES}
    observed = Counter()
    prompts = set()
    for row in data["entries"]:
        if set(row) != {"game", "difficulty", "seed", "split"}:
            raise ValueError("Invalid chance entry")
        game, d = row["game"], row["difficulty"]
        state = scenario(game, d, row["seed"])
        key, prompt = family(state), state.prompt()
        if key in seen[game] or prompt in prompts:
            raise ValueError("Duplicate scenario or reserved family")
        seen[game].add(key)
        prompts.add(prompt)
        observed[game, d, row["split"]] += 1
    if observed != expected:
        raise ValueError("Wrong chance split sizes")
    return data["entries"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.audit:
        entries = load(args.audit)
        print(len(entries), "scenarios", dict(Counter(row["split"] for row in entries)))
        return
    path = args.out
    if path.exists():
        parser.error(f"Refusing to overwrite {path}")
    entries = []
    for game in NAMES:
        histogram = Counter()
        for row, best in generate(game):
            entries.append(row)
            histogram[row["difficulty"], best] += 1
        print(game, sorted(histogram.items()), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump({"version": VERSION, "entries": entries}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
