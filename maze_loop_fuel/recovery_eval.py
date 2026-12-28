"""First-move diagnostics on frozen, matched recovery families."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

from scripts.loop_fuel.schema import check, digest, fingerprint

from .observations import COMPASS
from .recovery import first_open, release
from .reuse import PARENT
from .rl.policy import Policy
from .rl.train import load, write_json


@torch.inference_mode()
def evaluate(policy, groups):
    counts = defaultdict(Counter)
    results = []
    for i in range(0, len(groups), 4):
        chunk = groups[i : i + 4]
        prompts = [policy.encode(r["prompt"]) for g in chunk for r in g["rows"]]
        logits = policy.choice_logits(
            prompts, [[policy.tokens[d] for d in COMPASS]] * len(prompts)
        )
        check(torch.isfinite(logits).all().item(), "invalid action logits")
        probs = iter(logits.softmax(-1).tolist())
        for group in chunk:
            tally = counts[group["kind"]]
            actions = []
            for row in group["rows"]:
                p = next(probs)
                action = COMPASS[p.index(max(p))]
                first = first_open(row["prompt"])
                answer = row["answer"]
                tally["decisions"] += 1
                tally["correct"] += action == answer
                tally["first_open"] += first == action
                if answer != first:
                    tally["conflicts"] += 1
                    tally["correct_on_conflict"] += action == answer
                actions.append(
                    {
                        "action": action,
                        "target": answer,
                        "first_open": first,
                        "probabilities_NESW": p,
                    }
                )
            check(len(actions) == 2, "expected two decision variants")
            tally["pairs"] += 1
            tally["changed"] += actions[0]["action"] != actions[1]["action"]
            tally["both"] += all(a["action"] == a["target"] for a in actions)
            results.append(
                {
                    "family": fingerprint(group["layouts"]),
                    "kind": group["kind"],
                    "delay": group["delay"],
                    "actions": actions,
                }
            )
    return dict(counts), results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=PARENT)
    p.add_argument("--root", type=Path, default=Path("data/loop_fuel"))
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--split", choices=("dev", "transfer"), default="dev")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, action="append", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    groups = release(
        args.pilot,
        args.root,
        args.root / "maze_recovery_v1",
        expected_sha=args.manifest_sha256,
    )[args.split]
    results = []
    for path in args.checkpoint:
        model, tok, state = load(
            path, args.device, "custom" if args.device == "cuda" else "torch"
        )
        del state
        policy = Policy(model, tok, microbatch=8)
        check(policy.kw["cycles"] == 9, "expected nine cycles")
        counts, outcomes = evaluate(policy, groups)
        print(path, dict(counts), flush=True)
        results.append(
            {
                "checkpoint": str(path),
                "sha256": digest(path),
                "scores": counts,
                "outcomes": outcomes,
            }
        )
        del policy, model
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_json(
        args.out,
        {
            "device": args.device,
            "cycles": 9,
            "split": args.split,
            "manifest_sha256": args.manifest_sha256,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
