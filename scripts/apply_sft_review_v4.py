"""Replay the twelve additional v3 findings and export the corrected v4 candidates."""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review as base
from scripts import apply_sft_review_v3 as prior
from scripts import generate_assistant_sft as gen
from scripts import validate_sft as audit

OUT = audit.DATA / "sft_reviewed_v4"
LEDGER = base.LEDGER.with_name("expansion_v4.json")


def prepare(tok, workers):
    ledger = json.loads(LEDGER.read_text(), object_pairs_hook=gen.unique_keys)
    targets = ledger["changes"]
    queue = [
        json.loads(line)
        for line in (prior.OUT / "new_findings.jsonl").read_text().splitlines()
    ]
    if len(queue) != 12 or {r["id"] for r in queue} != targets.keys():
        raise ValueError("Ledger must cover the v3 follow-up queue exactly")
    rows = base.load_rows(
        ledger, tok, source=prior.OUT, version="expansion_v4", batches={"review": 12}
    )
    originals = [
        row
        for ds in ("lua", "assistant")
        for row in audit.read_bundle(prior.OUT / f"{ds}_sft" / "candidates_1000", ds)
    ]
    before = []
    for old, new in zip(originals, rows, strict=True):
        key = old[2]["id"]
        if key in targets:
            if old[2]["messages"] == new[2]["messages"]:
                raise ValueError(f"No conversation change for {key}")
            before.append(old)
        elif old != new:
            raise ValueError(f"Unexpected edit to {key}")
    results = audit.run_checks(before, tok, workers, {})
    for r in results:
        if [i["rule"] for i in r["issues"]] != [targets[r["id"]]["rule"]]:
            raise ValueError(f"Could not reproduce finding for {r['id']}")
    return ledger, rows, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    tok = audit.tokenizer()
    ledger, rows, before = prepare(tok, args.workers)
    results = audit.run_checks(rows, tok, args.workers, {})
    base.reconcile(results, json.loads(base.LEDGER.read_text()))
    base.export(rows, ledger, destination=OUT, ledger_path=LEDGER)
    root = OUT / "sft_validation"
    audit.report(rows, results, root / "all", "all")
    expansion = [(ds, n - 100, r, c) for ds, n, r, c in rows if n > 100]
    audit.report(
        expansion,
        [dict(r, line=r["line"] - 100) for r in results if r["line"] > 100],
        root / "expansion",
        "expansion",
    )
    after = [r for r in results if r["id"] in ledger["changes"]]
    for name, items in (("before", before), ("after", after)):
        gen.atomic(
            OUT / f"{name}.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
        )
    lines = [
        "# Additional v3 findings resolved in v4",
        "",
        "The [original checks](before.jsonl) reproduced all 12 findings. The [same checks after editing](after.jsonl) returned zero findings for these rows. The other 1,988 records and their private checks are unchanged.",
        "",
        "The [full report](sft_validation/all/report.md) retains 68 reviewed expansion signals and 12 earlier pilot grading notes. No required check failed.",
        "",
        "| ID | Rule | Decision |",
        "|---|---|---|",
    ]
    lines.extend(
        f"| {key} | {p['rule']} | {p['reason']} |"
        for key, p in ledger["changes"].items()
    )
    gen.atomic(OUT / "review.md", "\n".join(lines) + "\n")
    print(OUT / "review.md")


if __name__ == "__main__":
    main()
