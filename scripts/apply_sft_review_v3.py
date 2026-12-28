"""Apply the 15 second-sample decisions and run the current validator on both datasets."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review as v2
from scripts import generate_assistant_sft as gen
from scripts import review_sft_sample_v2 as sample
from scripts import validate_sft as audit

LEDGER = v2.LEDGER.with_name("expansion_v3.json")
OUT = audit.DATA / "sft_reviewed_v3"


def prepare(tok, workers):
    ledger = json.loads(LEDGER.read_text(), object_pairs_hook=gen.unique_keys)
    changes = ledger["changes"]
    decisions = {k: d for k, (d, _) in sample.NOTES.items() if d != "Keep"}
    if decisions != {k: p["decision"] for k, p in changes.items()}:
        raise ValueError("Second sample decisions and patch ledger disagree")
    original = sample.draw()
    before = audit.run_checks(original, tok, workers, {})
    for r in before:
        k = r["id"]
        rules = {i["rule"] for i in r["issues"]}
        if (
            r["status"] == "fail"
            or (k in changes and changes[k]["rule"] not in rules)
            or (k not in changes and rules)
        ):
            raise ValueError(f"Check original sample findings at {k}: {rules}")
    rows = v2.load_rows(
        ledger,
        tok,
        source=v2.OUT,
        version="expansion_v3",
        batches={"review": 14, "grader": 1},
    )
    return ledger, rows, before


def verify(results, before):
    """All 50 should be clean. Preserve unrelated findings and separate new ones."""
    targets = {r["id"] for r in before}
    failed = [
        r["id"]
        for r in results
        if r["status"] == "fail" or (r["id"] in targets and r["issues"])
    ]
    if failed or not targets.issubset({r["id"] for r in results}):
        raise ValueError(f"Validation failed or incomplete. Check {failed}")
    prior = json.loads(v2.LEDGER.read_text())
    known = prior["pilot_findings"].copy()
    known.update(
        {k: p["expected"] for k, p in prior["changes"].items() if "expected" in p}
    )
    new = []
    for r in results:
        issues = r["issues"].copy()
        for expected in known.pop(r["id"], []):
            if expected not in issues:
                raise ValueError(f"Recheck earlier findings at {r['id']}")
            issues.remove(expected)
        if issues:
            new.append(dict(r, issues=issues, status=audit.status(issues)))
    if known:
        raise ValueError("Missing previous validation results")
    return new


def report(ledger, rows, results, before, new):
    root = OUT / "sft_validation"
    audit.report(rows, results, root / "all", "all")
    group = [(ds, n - 100, r, c) for ds, n, r, c in rows if n > 100]
    subset = [dict(r, line=r["line"] - 100) for r in results if r["line"] > 100]
    audit.report(group, subset, root / "expansion", "expansion")
    ids = {r["id"] for r in before}
    after = [r for r in results if r["id"] in ids]
    for name, items in (
        ("sample_before", before),
        ("sample_after", after),
        ("new_findings", new),
    ):
        gen.atomic(
            OUT / f"{name}.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
        )
    lines = [
        "# Second sample corrections",
        "",
        "Updated 14 conversations and one private grader. The new checks detected all 15 original findings. All 50 sample rows now pass without flags.",
        "The [full run](sft_validation/all/report.md) covers 2,000 conversations. Both pilots and all rows outside the queue are unchanged.",
        "The [before](sample_before.jsonl) results use expansion line numbers. The [after](sample_after.jsonl) results use cumulative line numbers. Match by ID.",
        "",
        "| ID | Decision | Check | Change |",
        "|---|---|---|---|",
    ]
    for k, p in ledger["changes"].items():
        lines.append(f"| {k} | {p['decision']} | {p['rule']} | {p['reason']} |")
    lines.extend(
        [
            "",
            "## Additional review candidates",
            "",
            f"The extended checks surfaced {len(new)} other conversations. These [findings](new_findings.jsonl) require review. The full report also retains the 68 earlier expansion signals and 12 pilot grading notes.",
            "",
        ]
    )
    for rule, count in sorted(
        Counter(i["rule"] for r in new for i in r["issues"]).items()
    ):
        links = [
            f"[{r['id']}](sft_validation/all/queue.md#{r['id'].lower()})"
            for r in new
            if rule in {i["rule"] for i in r["issues"]}
        ]
        lines.append(f"- {rule} ({count}) · " + ", ".join(links))
    gen.atomic(OUT / "review.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    tok = audit.tokenizer()
    ledger, rows, before = prepare(tok, args.workers)
    results = audit.run_checks(rows, tok, args.workers, {})
    new = verify(results, before)
    v2.export(rows, ledger, destination=OUT, ledger_path=LEDGER)
    report(ledger, rows, results, before, new)
    print(OUT / "review.md")


if __name__ == "__main__":
    main()
