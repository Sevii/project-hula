"""Reproduce the 80 v6 findings and rebuild private Lua checks without editing messages."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review as base
from scripts import apply_sft_review_v6 as prior
from scripts import generate_assistant_sft as gen
from scripts import validate_sft as audit

LEDGER = base.LEDGER.with_name("expansion_v7.json")
OUT = audit.DATA / "sft_reviewed_v7"
QUEUE = prior.OUT / "sft_validation/all/queue.jsonl"
ACTIONS = {
    "boundary_test": ("boundary_survived", 7, "reviewed_mutation"),
    "strict_comparator": ("boundary_survived", 6, "reviewed_mutation"),
    "empty_input": ("edit_unchanged_passes", 2, "edit_original"),
    "expected_error": ("snippet_error", 4, "expected_error"),
    "equivalent_boundary": ("boundary_survived", 61, "direction_mutation"),
}


def prepare(tok, workers):
    ledger = json.loads(LEDGER.read_text(), object_pairs_hook=gen.unique_keys)
    changes = ledger["changes"]
    if audit.lua.digest(QUEUE.read_bytes()) != ledger["queue_sha256"]:
        raise ValueError("Original queue changed")
    queue = {r["id"]: r for r in map(json.loads, QUEUE.read_text().splitlines())}
    if changes.keys() != queue.keys() or Counter(
        p["action"] for p in changes.values()
    ) != {k: v[1] for k, v in ACTIONS.items()}:
        raise ValueError("Review decisions do not cover the queue")
    # Load and verify both export scopes first. Only overlay private fixtures,
    # including pilot checks, so record provenance and training inputs stay intact.
    rows = base.load_rows(dict(ledger, changes={}), tok, source=prior.OUT, batches={})
    targets = [row for row in rows if row[2]["id"] in changes]
    if len(targets) != 80 or sum(n <= 100 for _, n, _, _ in targets) != 12:
        raise ValueError("Missing pilot or expansion rows")
    before = audit.run_checks(targets, tok, workers, {})
    for result in before:
        k = result["id"]
        rule = ACTIONS[changes[k]["action"]][0]
        if result["issues"] != queue[k]["issues"] or [
            i["rule"] for i in result["issues"]
        ] != [rule]:
            raise ValueError(f"Could not reproduce the v6 finding at {k}")
    for ds, n, r, c in targets:
        k = r["id"]
        patch = changes[k]["private"]
        if (
            ds != "lua"
            or n != queue[k]["line"]
            or "review_sha256" not in patch
            or patch.keys()
            - {
                "tests",
                "additional_lua_fresh_state",
                "review_sha256",
                "equivalent_boundary",
                "expected_error",
            }
        ):
            raise ValueError(f"Invalid review scope at {k}")
        rows[n - 1] = (ds, n, r, {**c, **patch})
    return ledger, rows, before


def verify(ledger, results):
    if len(results) != 2000 or any(r["issues"] for r in results):
        failed = {r["id"]: r["issues"] for r in results if r["issues"]}
        raise ValueError(f"Incomplete validation or unresolved issues: {failed}")
    by_id = {r["id"]: r for r in results}
    for k, patch in ledger["changes"].items():
        ran = by_id[k]["checks"]
        if "review_integrity" not in ran or ACTIONS[patch["action"]][2] not in ran:
            raise ValueError(f"Missing reviewed check at {k}")


def verify_export(ledger):
    for ds in ("lua", "assistant"):
        for scope in ("expansion_900", "candidates_1000"):
            path = Path(f"{ds}_sft") / scope
            for name in ("records.jsonl", "candidates.jsonl"):
                if (OUT / path / name).read_bytes() != (
                    prior.OUT / path / name
                ).read_bytes():
                    raise ValueError(f"Unexpected change to {path / name}")

            def checks(root, path=path):
                return [
                    json.loads(s)
                    for s in (root / path / "checks.jsonl").read_text().splitlines()
                ]

            changed = {
                a["id"]
                for a, b in zip(checks(prior.OUT), checks(OUT), strict=True)
                if a != b
            }
            expected = {
                k
                for k in ledger["changes"]
                if ds == "lua" and (scope == "candidates_1000" or int(k[1:]) > 100)
            }
            if changed != expected:
                raise ValueError(f"Unexpected private edits in {path}")


def report(ledger, rows, before, results):
    root = OUT / "sft_validation"
    audit.report(rows, results, root / "all", "all")
    expansion = [(ds, n - 100, r, c) for ds, n, r, c in rows if n > 100]
    audit.report(
        expansion,
        [dict(r, line=r["line"] - 100) for r in results if r["line"] > 100],
        root / "expansion",
        "expansion",
    )
    after = {r["id"]: r for r in results}
    reviewed = [
        {
            "before": r,
            "after": after[r["id"]],
            "action": ledger["changes"][r["id"]]["action"],
            "reason": ledger["changes"][r["id"]]["reason"],
        }
        for r in before
    ]
    gen.atomic(
        OUT / "reviewed.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reviewed),
    )
    lines = [
        "# V7 Lua grading review",
        "",
        "All 80 findings in the [v6 queue](../sft_reviewed_v6/sft_validation/all/queue.md) were reproduced. Only private Lua checks changed, covering 12 pilots and 68 expansion examples. Both [Lua](lua_sft/candidates_1000/candidates.jsonl) and [assistant](assistant_sft/candidates_1000/candidates.jsonl) training exports match v6 byte for byte.",
        "",
        "The [full validation](sft_validation/all/report.md) and [expansion validation](sft_validation/expansion/report.md) have no open findings. The [before and after results](reviewed.jsonl) show which checks ran on each row. Clean results do not guarantee correctness on unseen inputs.",
        "",
        "## What changed",
        "",
        "- Seven tests now cover the missed boundary. Six more check strict ordering by comparing an element with itself.",
        "- Two empty-input tests detect attempted element reads, distinguishing an explicit early return from a loop that happens to produce the same output.",
        "- Four explanations deliberately show failing snippets. Each requires the exact reviewed runtime error and a working correction with the expected output.",
        "- In 61 cases, toggling equality does not change the required result. The validator still executes that variant and now also reverses the same comparison. Every reversal must fail an assertion. The review is bound to the messages and private checks, so changing them requires a fresh review.",
        "",
        "## Decisions",
        "",
        "| ID | Source | Check | Reason |",
        "|---|---|---|---|",
    ]
    for row in reviewed:
        k = row["before"]["id"]
        source = "Pilot" if row["before"]["line"] <= 100 else "Expansion"
        lines.append(
            f"| {k} | {source} | {row['action'].replace('_', ' ')} | {row['reason']} |"
        )
    gen.atomic(OUT / "review.md", "\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = p.parse_args()
    tok = audit.tokenizer()
    ledger, rows, before = prepare(tok, args.workers)
    results = audit.run_checks(rows, tok, args.workers, {})
    verify(ledger, results)
    base.export(
        rows,
        ledger,
        destination=OUT,
        ledger_path=LEDGER,
        scope="Reviewed Lua grading checks. Training messages unchanged from v6. Supervise the last answer and EOS.",
    )
    verify_export(ledger)
    report(ledger, rows, before, results)
    print(OUT / "review.md")


if __name__ == "__main__":
    main()
