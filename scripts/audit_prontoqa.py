"""Audit saved PrOntoQA splits and earlier milestones without printing held-out examples.

Run from the project root with python3 -m scripts.audit_prontoqa <release>.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.generate_prontoqa import CONFIG, completion, digest
from shared.posttrain.prontoqa_io import held_out, rows
from shared.posttrain.verifiers.prontoqa import (
    normalized_prompt,
    require,
    verify_dataset,
    verify_release,
)


def check_history(root: Path, stages: dict) -> dict:
    """Check exact row bytes by ID despite the different training shuffles."""
    totals = {}
    for name in ("train.jsonl", "reason.jsonl", "direct.jsonl"):
        prior = {}
        for stage, quotas in stages.items():
            ids = json.loads((root / "subsets" / f"{stage}.json").read_text())
            require(len(ids) == 2 * sum(quotas.values()), f"wrong {stage} size")
            with (root.parent / stage / name).open("rb") as stream:
                saved = {}
                for line in stream:
                    pid = json.loads(line)["problem_id"]
                    require(pid not in saved, f"duplicate record in {stage}/{name}")
                    saved[pid] = line
            require(sorted(saved) == ids, f"incorrect {stage} membership in {name}")
            require(
                prior.items() <= saved.items(),
                f"earlier rows changed in {stage}/{name}",
            )
            prior = saved
            totals[stage] = len(ids)
        with (root / name).open("rb") as stream:
            for line in stream:
                old = prior.pop(json.loads(line)["problem_id"], None)
                require(old is None or old == line, f"earlier row changed in {name}")
        require(not prior, f"missing earlier examples in {name}")
    return totals


def check_targets(root: Path) -> dict:
    """Cross-check all six curriculum targets against independently verified exports."""
    visible = Counter()
    for item, proof, direct in zip(
        rows(root / "train.jsonl"),
        rows(root / "reason.jsonl"),
        rows(root / "direct.jsonl"),
        strict=True,
    ):
        answer = direct["target"]
        trace = (
            proof["target"]
            .removesuffix(answer)
            .removeprefix("<think>")
            .removesuffix("</think>")
        )
        lines = trace.splitlines()
        require(len(lines) == 1 + 2 * item["hops"], "wrong number of proof sentences")
        for remove in (0, 1, 2, 4, 8, "all"):
            # The first deduction includes the initial fact, subsequent ones use two lines.
            removed = item["hops"] if remove == "all" else remove
            keep = lines[2 * removed + 1 :] if removed else lines
            suffix = "<think>" + "\n".join(keep) + "</think>" if keep else ""
            require(
                completion(item, remove) == suffix + answer,
                "partial or incorrect deduction",
            )
            visible[str(remove)] += bool(keep)
    return dict(visible)


def audit(root: Path, *, history=False) -> dict:
    config = json.loads(CONFIG.read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    require(manifest["stage"] == "full", "expected the full release")
    require(manifest["config_sha256"] == digest(CONFIG), "generation config changed")
    require(
        manifest["source_commit"] == config["source"]["commit"],
        "source revision changed",
    )
    splits = config["splits"]
    require(set(manifest["splits"]) == set(splits), "incorrect set of splits")
    require(
        manifest["train_pairs_by_hop"] == splits["train"]["pairs_by_hop"],
        "training quotas changed",
    )
    reports = {"train": verify_release(root)}
    ids, prompts, families = set(), set(), set()

    def disjoint(records, name):
        local_families = set()
        for item in records:
            require(item["template_id"] == splits[name]["template"], "wrong template")
            require(item["verification_status"] == "verified", "unchecked record")
            pid, family = item["problem_id"], item["family_id"]
            prompt = normalized_prompt(item["question"])
            require(
                pid not in ids and prompt not in prompts,
                "repeated ID or prompt across splits",
            )
            require(family not in families, "family reused across splits")
            ids.add(pid)
            prompts.add(prompt)
            local_families.add(family)
            yield item
        families.update(local_families)

    for _ in disjoint(rows(root / "train.jsonl"), "train"):
        pass
    for name, spec in splits.items():
        if name == "train":
            continue
        records = disjoint(held_out(root / name), name)
        report = verify_dataset(records, spec["pairs_by_hop"], name)
        declared = manifest["splits"][name]
        require(
            all(declared[k] == v for k, v in report.items()), f"{name} totals changed"
        )
        reports[name] = report

    summary = {
        "unique_prompts": len(prompts),
        "unique_families": len(families),
        "deductions": sum(r["deductions"] for r in reports.values()),
        "splits": reports,
        "training_targets_with_visible_steps": check_targets(root),
    }
    if history:
        summary["preserved_examples"] = check_history(
            root, config["nested_train_subsets"]
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--history",
        action="store_true",
        help="Compare all three earlier sibling releases",
    )
    args = parser.parse_args()
    print(json.dumps(audit(args.root, history=args.history), indent=2))
