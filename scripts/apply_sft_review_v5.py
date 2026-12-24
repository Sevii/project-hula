"""Apply the third sample review to v4, replay its probes and export v5 offline."""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review as base
from scripts import apply_sft_review_v4 as prior
from scripts import generate_assistant_sft as gen
from scripts import review_sft_sample_v3 as sample
from scripts import validate_sft as audit

LEDGER = base.LEDGER.with_name("expansion_v5.json")
OUT = audit.DATA / "sft_reviewed_v5"


def prepare(tok):
    ledger = json.loads(LEDGER.read_text(), object_pairs_hook=gen.unique_keys)
    edits = ledger["changes"]
    queue = [
        json.loads(line)
        for line in (sample.REPORT / "queue.jsonl").read_text().splitlines()
    ]
    decisions = {k: d for k, (d, _) in sample.NOTES.items() if d != "Keep"}
    for records in (queue, [dict(p, id=k) for k, p in edits.items()]):
        if len(records) != 17 or {r["id"]: r["decision"] for r in records} != decisions:
            raise ValueError("The ledger must cover all 17 reviewed IDs and decisions")
    rows = base.load_rows(
        ledger,
        tok,
        source=prior.OUT,
        version="expansion_v5",
        batches={"review": 15, "grader": 2},
    )
    source = [
        r
        for ds in ("lua", "assistant")
        for r in audit.read_bundle(prior.OUT / f"{ds}_sft" / "candidates_1000", ds)
    ]
    queued = {r["id"]: r for r in queue}
    for old, new in zip(source, rows, strict=True):
        k = old[2]["id"]
        if k not in edits:
            if old != new:
                raise ValueError(f"Unexpected edit to {k}")
            continue
        if (
            old[2]["messages"] != queued[k]["messages"]
            or old[3] != queued[k]["private"]
        ):
            raise ValueError(f"Stale review at {k}")
        unchanged = old[2]["messages"] == new[2]["messages"]
        if unchanged != (decisions[k] == "Grader") or old[3] == new[3]:
            raise ValueError(f"Incorrect edit scope at {k}")
    return ledger, rows


def replay(rows):
    selected = {r["id"]: (r, c) for _, _, r, c in rows if r["id"] in sample.NOTES}
    if selected.keys() != sample.NOTES.keys():
        raise ValueError("Missing third sample rows")
    evidence = {}
    for k, (r, c) in selected.items():
        outcome = sample.probe(k, r["messages"], c)
        if outcome.startswith("Probe failed") or outcome == "Fault missed":
            raise ValueError(f"Unresolved sample probe at {k}: {outcome}")
        evidence[k] = outcome
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    tok = audit.tokenizer()
    ledger, rows = prepare(tok)
    evidence = replay(rows)
    results = audit.run_checks(rows, tok, args.workers, {})
    base.reconcile(results, json.loads(base.LEDGER.read_text()))
    reviewed = [
        dict(r, probe=evidence[r["id"]]) for r in results if r["id"] in evidence
    ]
    if any(r["issues"] for r in reviewed):
        raise ValueError("Unexpected third sample finding")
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
    gen.atomic(
        OUT / "sample_after.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reviewed),
    )
    lines = [
        "# Third sample corrections",
        "",
        "Updated 15 conversations and two private graders. The remaining 1,983 records and checks match v4. The [original review](../sft_sample_review_v3/sample.md) is preserved.",
        "",
        "All 50 [rechecked sample rows](sample_after.jsonl) passed the automated checks. All 15 independent Lua probes passed, all three sets of assertions rejected the injected faults and all six traces matched. Text decisions are based on review of the prompts, responses and rubrics.",
        "",
        "The [full validation](sft_validation/all/report.md) retains 68 earlier expansion signals and 12 pilot grading notes. All 2,000 rows passed required checks.",
        "",
        "| ID | Original decision | Correction |",
        "|---|---|---|",
    ]
    lines.extend(
        f"| {k} | {p['decision']} | {p['reason']} |"
        for k, p in ledger["changes"].items()
    )
    gen.atomic(OUT / "review.md", "\n".join(lines) + "\n")
    print(OUT / "review.md")


if __name__ == "__main__":
    main()
