"""Reconstruct v1 from the pinned source catalogs. Evaluation loads v1.json directly."""

import argparse
import hashlib
import json
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from random import Random

from maze_loop_fuel.layouts import layout_id, pack, reserved
from shared.evaluation.maze import generate

from .. import GAMES
from ..chance import NAMES, catalog, optimal, scenario
from ..expedition import Expedition, opening_values
from ..rl import islands, manifest
from . import puzzles
from .suite import TITLES, VERSION, size

SOURCE = {
    "chance": "2f67f417eeb8e9a7a3c87e10319eac1312a677b9c56065779ef12043046e3e67",
    "islands": "4c0053eee975237b5c89ecb445487463786aa0c1d5dfd6e8837480fcd0dd95ca",
    "routes": "72cb7ce2fdd5fb6f1e200ae6a4458bad73b04663aef79a609e137f00a9690666",
    "maze": "08ffce1cd6e29cb8d318206efb826d66e204010e3c7b9c9a3042be659d1cd3bf",
}


def _inputs(root):
    base = root / "arcade/outputs"
    chance = base / "chance-v1.json"
    boards = root / "maze_loop_fuel/outputs/pilot/boards.jsonl"
    pilot = base / "rl/islands-v1/manifest.json"
    routes = base / "rl/routes-v1/manifest.json"
    a, small = manifest.load(pilot)
    b, long = manifest.load(routes, against=pilot)
    if {
        "chance": hashlib.sha256(chance.read_bytes()).hexdigest(),
        "maze": hashlib.sha256(boards.read_bytes()).hexdigest(),
        "islands": a,
        "routes": b,
    } != SOURCE:
        raise ValueError("Unexpected source catalogs")
    blocked = reserved()[0]
    for line in boards.read_text().splitlines():
        blocked.update(layout_id(v[0]) for v in json.loads(line)["boards"])
    return catalog.load(chance), blocked, small, long


def _chance(rows, game, tier, split, count, rng):
    source = "val" if split == "dev" else "test"
    seeds = [
        r["seed"]
        for r in rows
        if (r["game"], r["difficulty"], r["split"]) == (game, tier, source)
    ]
    rng.shuffle(seeds)
    # Round-robin over optimal openings, rather than mostly rewarding one key.
    buckets = defaultdict(deque)
    for seed in seeds[:32]:
        buckets[optimal(scenario(game, tier, seed))].append(seed)
    if len(seeds) < count:
        raise ValueError("Insufficient chance scenarios")
    selected = []
    while len(selected) < count:
        for bucket in buckets.values():
            if bucket and len(selected) < count:
                selected.append({"seed": bucket.popleft()})
    rng.shuffle(selected)
    return selected


def _expedition(small, long, used, tier, split, count, rng):
    if tier >= 4 and split == "dev":
        # The original curricula reserve all large islands for transfer.
        result = []
        while len(result) < count:
            island = islands.generate_route(tier, rng.getrandbits(48))
            key = islands.family(island.rows)
            if key in used:
                continue
            try:
                values, _ = opening_values(
                    Expedition(island, 0).start, limit=manifest.STATE_LIMIT
                )
            except OverflowError:
                continue
            if len(set(values.values())) > 1:
                used.add(key)
                result.append(asdict(island))
        return result
    source = "transfer" if tier >= 4 else "val" if split == "dev" else "test"
    result = []
    banks = [small] if tier == 1 else [small, long]
    for bank in banks:
        pool = [r.island for r in bank if r.tier == tier and r.split == source]
        result.extend(asdict(s) for s in rng.sample(pool, count // len(banks)))
    return result


def _mazes(tier, blocked, rng):
    for _ in range(10000):
        seed = rng.getrandbits(48)
        key = layout_id(pack(generate(tier + 2, seed, 0), "")[0])
        if key not in blocked:
            blocked.add(key)
            yield {"seed": seed}


def build(root):
    chances, blocked, small, long = _inputs(root)
    used = manifest.RESERVED | {e.family for e in small + long}
    rows = []
    for game in TITLES:
        if game in GAMES:
            seen = puzzles.reserved(game)
        for tier in range(1, 6):
            rng = Random(f"v1:{game}:{tier}")
            if game in GAMES:
                params = list(puzzles.levels(game, tier, rng, 10, seen))
            elif game == "maze":
                mazes = _mazes(tier, blocked, rng)
                params = [next(mazes) for _ in range(10)]
            for split in ("dev", "test"):
                n = size(split, game, tier)
                if game in NAMES:
                    batch = _chance(chances, game, tier, split, n, rng)
                elif game == "expedition":
                    batch = _expedition(small, long, used, tier, split, n, rng)
                else:
                    batch, params = params[:n], params[n:]
                for i, p in enumerate(batch):
                    rows.append(
                        {
                            "id": f"{split}/{game}/{tier}/{i}",
                            "game": game,
                            "tier": tier,
                            "split": split,
                            "params": p,
                        }
                    )
    return {"version": VERSION, "sources": SOURCE, "cases": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = build(Path(__file__).resolve().parents[2])
    with args.out.open("x") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    print(len(data["cases"]), "cases", manifest.digest(data))


if __name__ == "__main__":
    main()
