"""Greedy public decisions and exact two-day returns on orchard_pairs_v1 dev."""

import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path
from statistics import mean

import torch

from arcade.benchmark.runner import expected
from arcade.chance import scenario
from arcade.rl.policy import DirectPolicy
from maze_loop_fuel.rl.train import load, write_json
from scripts.loop_fuel.schema import check, digest
from scripts.orchard_curriculum import OUT, decisions


def grade(groups, picks):
    counts = Counter()
    episodes = []
    for g in groups:
        opens = []
        for seed, side in zip(g["scenario_seeds"], g["sides"], strict=True):
            state = scenario("orchard", 2, seed)
            check(list(decisions(state)) == side, "wrong decision roster")
            actions = [picks[r["text"]] for r in side]
            hits = [a == r["label"] for a, r in zip(actions, side, strict=True)]
            opens.append(actions[0])
            counts.update(actions)
            counts["correct"] += sum(hits)
            counts["opening_correct"] += hits[0]
            mode = "switch" if side[2]["label"] != side[3]["label"] else "stay"
            counts[mode + "_both"] += hits[2] and hits[3]
            counts[mode + "_scenarios"] += 1
            score = expected(state, lambda text, keys: picks[text])
            episodes.append(
                {"family": g["family"], "seed": seed, "actions": actions, **score}
            )
        counts["opening_changed"] += opens[0] != opens[1]
        counts["opening_both"] += all(
            a == side[0]["label"] for a, side in zip(opens, g["sides"], strict=True)
        )
    return {
        "families": len(groups),
        "scenarios": len(episodes),
        "decisions": len(picks),
        "counts": dict(counts),
        "means": {
            k: mean(r[k] for r in episodes) for k in ("points", "regret", "score")
        },
        "episodes": episodes,
    }


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    info = OUT / "manifest.json"
    path = OUT / "dev.jsonl"
    check(digest(info) == args.manifest_sha256, "wrong orchard release")
    check(
        digest(path) == json.loads(info.read_text())["files"][path.name],
        "wrong dev data",
    )
    groups = [json.loads(line) for line in path.open()]
    rows = [r for g in groups for side in g["sides"] for r in side]
    result = {
        "release": args.manifest_sha256,
        "split": "dev",
        "cycles": 9,
        "results": {},
    }
    for key in ("F", "U", "optimal"):
        output = grade(
            groups, {r["text"]: r["label"] if key == "optimal" else key for r in rows}
        )
        del output["episodes"]
        result["results"][key] = output
    for name, checkpoint, sha in args.model:
        check(
            name not in result["results"] and digest(checkpoint) == sha, "wrong parent"
        )
        model, tok, state = load(Path(checkpoint), "cpu", "torch")
        del state
        policy = DirectPolicy(model, tok)
        check(policy.kw["cycles"] == 9, "wrong cycles")
        picks = {}
        for chunk in batched(rows, 8):
            prompts = [policy._prompt(r["text"]) for r in chunk]
            choices = [[policy.tokens[k] for k in r["actions"]] for r in chunk]
            logits = policy.choice_logits(prompts, choices)
            check(torch.isfinite(logits).all().item(), "nonfinite decisions")
            for row, i in zip(chunk, logits.argmax(-1).tolist(), strict=True):
                picks[row["text"]] = row["actions"][i]
        check(len(picks) == len(rows) == 800, "duplicate or missing public prompts")
        output = grade(groups, picks)
        output.update(checkpoint=checkpoint, sha256=sha)
        print(name, output["counts"], output["means"], flush=True)
        result["results"][name] = output
        del policy, model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "CHECKPOINT", "SHA256"),
    )
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
