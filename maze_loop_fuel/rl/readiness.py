"""Measure live reward variation separately on each training tier, without updates."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

from scripts.loop_fuel.schema import check, digest, fingerprint

from ..holdouts import board_key
from ..layouts import pack
from ..reuse import DEST, PARENT
from .boards import Roster, batch_id
from .environment import MazeEnv, summarize
from .policy import Policy
from .train import load, write_json

SEED = 241228
GROUPS = 64
SAMPLES = 4
POOLS = {
    "maze_rollouts_v3": "86d7228d966c287d9a20e5c62d329cc0d1c8c02880dbb3691d8b9091c4be5de9",
    "maze_rollouts_v3_hard": "ff9b6e2ca016099fb799632e7715bb24c8e9e61467fa8c48245adaa1839e9ad8",
}


def pool_files(root):
    for name, sha in POOLS.items():
        folder = root / name
        manifest = folder / "manifest.json"
        check(digest(manifest) == sha, "wrong v3 source manifest")
        rows = folder / "train_rollouts.jsonl"
        check(
            digest(rows) == json.loads(manifest.read_text())["train_rollouts_sha256"],
            "wrong v3 rows",
        )
        yield rows


def probe_starts(roster, root):
    """Exclude both supervised route pools from procedural probes."""
    used = set()
    for path in pool_files(root):
        with path.open() as f:
            used.update(json.loads(line)["board_key"] for line in f)
    check(len(used) == 6369 and used.isdisjoint(roster.excluded), "v3 roster overlap")
    tiers = {str(n): [] for n in (4, 5, 6)}
    for batch in roster.schedule(steps=576, batch_size=1, source="games", seed=SEED):
        board = batch[0].board
        group = tiers[str(board.size)]
        if len(group) < GROUPS and board_key(board) not in used:
            group.append(batch)
    tiers["pairs"] = roster.schedule(
        steps=GROUPS, batch_size=1, source="pairs", seed=SEED
    )
    for batches in tiers.values():
        check(
            len({batch_id(b) for b in batches}) == GROUPS,
            "insufficient distinct starts",
        )
    return tiers


def summarize_groups(groups):
    check(len(groups) == GROUPS, "expected 64 starts")
    stops = Counter()
    varied = successful = mixed = 0
    for reports in groups:
        check(len(reports) == SAMPLES, "expected four candidates")
        varied += len({r["reward"] for r in reports}) > 1
        # A paired start succeeds only if both games reach the goal in one sample.
        hits = sum(r["solved"] == r["episodes"] for r in reports)
        successful += hits > 0
        mixed += 0 < hits < SAMPLES
        for r in reports:
            stops.update(r["stops"])
    return {
        "groups": len(groups),
        "varied_groups": varied,
        "successful_starts": successful,
        "mixed_solve_groups": mixed,
        "stops": dict(stops),
        "eligible": varied >= 16 and successful >= 8,
    }


def replay(start, result):
    env = MazeEnv(start)
    env.reset()
    for action in result["moves"]:
        env.step(action)
    check(
        result == env.result("context" if result["stop"] == "context" else None),
        "probe replay mismatch",
    )


def verify(args):
    """Recreate the roster and rescore saved actions without loading the model."""
    summary = json.loads((args.out / "summary.json").read_text())
    path = args.out / "groups.jsonl"
    roster = Roster(args.pilot, args.reuse)
    tiers = probe_starts(roster, args.root)
    check(summary["sha256"] == args.parent_sha256, "wrong parent")
    check(digest(path) == summary["groups_sha256"], "modified probe trajectories")
    check(
        summary["version"] == "maze_probe_v1"
        and summary["pools"] == POOLS
        and summary["holdouts"] == roster.holdouts.metadata()
        and summary["inference"]["cycles"] == 9
        and summary["seed"] == SEED
        and summary["samples"] == SAMPLES
        and summary["temperature"] == 1
        and summary["updates"] == 0
        and summary["tiers"].keys() == tiers.keys(),
        "wrong probe recipe",
    )
    counts = {}
    with path.open() as stream:
        for tier_index, (tier, batches) in enumerate(tiers.items()):
            groups = []
            totals = Counter()
            for i, batch in enumerate(batches):
                row = json.loads(stream.readline())
                check(
                    row["tier"] == tier
                    and row["seed"] == SEED + tier_index * GROUPS + i
                    and row["batch_id"] == batch_id(batch)
                    and row["starts"] == [pack(s.board, s.prefix) for s in batch],
                    "wrong probe start",
                )
                for candidate in row["candidates"]:
                    outcomes = candidate["outcomes"]
                    for start, episode in zip(batch, outcomes, strict=True):
                        replay(start, episode)
                    check(
                        candidate == dict(**summarize(outcomes), outcomes=outcomes),
                        "wrong candidate score",
                    )
                    for key in ("episodes", "solved", "steps", "wall_hits"):
                        totals[key] += candidate[key]
                    totals["candidates"] += 1
                    totals["all_solved"] += candidate["solved"] == len(batch)
                groups.append(row["candidates"])
            actual = summarize_groups(groups)
            actual["schedule"] = fingerprint([batch_id(b) for b in batches])
            check(
                all(summary["tiers"][tier][k] == v for k, v in actual.items()),
                "inconsistent probe summary",
            )
            counts[tier] = dict(totals)
        check(not stream.read(), "extra probe data")
    check(
        summary["all_eligible"]
        == all(t["eligible"] for t in summary["tiers"].values()),
        "inconsistent eligibility",
    )
    return counts


class ProbePolicy(Policy):
    # Candidates with identical prefixes share a forward pass, then sample independently.
    def choice_logits(self, prompts, choices):
        unique = {}
        indices = []
        for p, c in zip(prompts, choices, strict=True):
            indices.append(unique.setdefault((tuple(p), tuple(c)), len(unique)))
        ps, cs = zip(*unique)
        logits = super().choice_logits([list(p) for p in ps], list(cs))
        return logits[indices]


@torch.inference_mode()
def run(args):
    check(digest(args.ckpt) == args.parent_sha256, "wrong parent")
    torch.set_num_threads(args.threads)
    roster = Roster(args.pilot, args.reuse)
    tiers = probe_starts(roster, args.root)
    model, tok, state = load(
        args.ckpt, args.device, "custom" if args.device == "cuda" else "torch"
    )
    del state
    policy = ProbePolicy(model, tok, microbatch=8, temperature=1.0)
    check(policy.kw["cycles"] == 9, "expected nine cycles")
    result = {
        "version": "maze_probe_v1",
        "checkpoint": str(args.ckpt),
        "sha256": args.parent_sha256,
        "device": args.device,
        "inference": policy.kw,
        "seed": SEED,
        "samples": SAMPLES,
        "temperature": 1,
        "holdouts": roster.holdouts.metadata(),
        "pools": POOLS,
        "updates": 0,
        "tiers": {},
    }
    args.out.mkdir(exist_ok=True, parents=True)
    check(not (args.out / "summary.json").exists(), "existing probe")
    with (args.out / "groups.jsonl").open("x") as stream:
        for tier_index, (tier, batches) in enumerate(tiers.items()):
            t = time.monotonic()
            groups = []
            for i, batch in enumerate(batches):
                seed = SEED + tier_index * GROUPS + i
                torch.manual_seed(seed)
                reports = []
                for roll in policy.rollout("direct", batch, SAMPLES):
                    for start, episode in zip(batch, roll.outcomes, strict=True):
                        replay(start, episode)
                    reports.append(
                        dict(**summarize(roll.outcomes), outcomes=roll.outcomes)
                    )
                groups.append(reports)
                print(
                    json.dumps(
                        {
                            "tier": tier,
                            "seed": seed,
                            "batch_id": batch_id(batch),
                            "starts": [pack(s.board, s.prefix) for s in batch],
                            "candidates": reports,
                        },
                        allow_nan=False,
                    ),
                    file=stream,
                    flush=True,
                )
                if i % 8 == 0:
                    print(tier, i + 1, round(time.monotonic() - t, 1), flush=True)
            result["tiers"][tier] = dict(
                **summarize_groups(groups),
                schedule=fingerprint([batch_id(b) for b in batches]),
                seconds=time.monotonic() - t,
            )
    result["groups_sha256"] = digest(args.out / "groups.jsonl")
    result["all_eligible"] = all(r["eligible"] for r in result["tiers"].values())
    write_json(args.out / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ckpt", type=Path)
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--parent-sha256", required=True)
    p.add_argument("--pilot", type=Path, default=PARENT)
    p.add_argument("--reuse", type=Path, default=DEST)
    p.add_argument("--root", type=Path, default=Path("data/loop_fuel"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    options = p.parse_args()
    if options.verify:
        print(json.dumps(verify(options), indent=2))
    else:
        run(options)
