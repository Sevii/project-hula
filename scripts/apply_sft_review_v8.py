"""Replay the three Lua diversity review batches against v7 and export validated v8."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review as base
from scripts import apply_sft_review_v7 as prior
from scripts import audit_sft_diversity as diversity
from scripts import generate_assistant_sft as gen
from scripts import generate_lua_sft as lua
from scripts import sft_lua_checks as checks
from scripts import validate_sft as audit

LEDGER = base.LEDGER.with_name("expansion_v8.json")
OUT = audit.DATA / "sft_reviewed_v8"
MODEL = "gpt-6-luna"
# Inverse operations on the same format belong in a common split.
RELATED = {
    "I161": "percent-encoding",
    "I311": "percent-encoding",
    "I316": "token-framing",
    "I346": "token-framing",
    "I269": "file-extensions",
    "F172": "file-extensions",
    "I322": "suffixes",
    "E215": "suffixes",
    "I215": "matrix-reindexing",
    "I356": "matrix-reindexing",
    "I295": "grid-totals",
    "I252": "grid-totals",
    "I318": "nested-path",
    "I335": "nested-path",
}


def shapes(rows):
    records = [dict(r, dataset=ds) for ds, _, r, _ in rows if ds == "lua"]
    groups = diversity.repeated_groups(records, map(diversity.features, records), [])
    return {
        g["label"]: g["ids"].split() for g in groups if g["kind"] == "solution_shape"
    }


def assignments(ledger, original):
    groups = ledger["groups"]
    if (
        len(original) != 48
        or sum(map(len, original.values())) != 130
        or groups.keys() != original.keys()
    ):
        raise ValueError("Expected the 48 v7 Lua groups covering 130 rows")
    batches = {}
    for index, (label, members) in enumerate(original.items()):
        decision = groups[label]
        if (
            decision["ids"] != members
            or decision["batch"] != "ABC"[index % 3]
            or not decision["reason"].strip()
            or set(members) <= ledger["changes"].keys()
        ):
            raise ValueError(
                f"Missing rationale, wrong assignment or no retained example in {label}"
            )
        for key in members:
            if key in ledger["changes"]:
                batches[key] = decision["batch"]
    if batches.keys() != ledger["changes"].keys():
        raise ValueError("Replacement outside reviewed groups")
    return batches


def substitute(row, patch, batch, tok, *, author=MODEL):
    ds, n, old, _ = row
    key = old["id"]
    if ds != "lua" or n <= 100 or key[0] not in "IFET" or not patch["reason"].strip():
        raise ValueError(f"Invalid replacement at {key}")
    if set(patch) != {"user", "answer", "private", "difficulty", "topic", "reason"}:
        raise ValueError(f"Unexpected replacement fields at {key}")
    private = patch["private"]
    fixture, counts = lua.validate(
        key,
        {
            **private,
            "user": patch["user"],
            "assistant": patch["answer"],
            "topic": patch["topic"],
            "difficulty": patch["difficulty"],
        },
        tok,
    )
    required = {"focus", *fixture}
    needs_probe = key in checks.reviewed.PROBES
    if needs_probe:
        required.add("replacement_probe")
    if private.keys() != required or not all(
        isinstance(v, str) and v.strip() for v in private.values()
    ):
        raise ValueError(
            f"Missing or stale fixtures for {key}: expected {sorted(required)}"
        )
    messages = [
        {"role": "user", "content": patch["user"]},
        {"role": "assistant", "content": patch["answer"]},
    ]
    if any(
        a == b for a, b in zip(messages, old["messages"], strict=True)
    ) or counts != gen.measure(messages, tok):
        raise ValueError(f"Partial replacement or token mismatch for {key}")
    # Rebuild from the stable identity fields to avoid inheriting provider usage,
    # prior assessments, old grading exceptions, or an unrelated task family.
    record = {
        k: old[k]
        for k in (
            "id",
            "split",
            "primary_intent",
            "runtime",
            "output_format",
            "check_id",
        )
    }
    record.update(
        family_id=f"lua-v8-{RELATED.get(key, key)}",
        topic=patch["topic"],
        difficulty=patch["difficulty"],
        messages=messages,
        tokens=counts,
        execution="passed",
        edits=[patch["reason"]],
        review_status="diversity_reviewed",
        provenance={
            "provider": "Codex",
            "model": author,
            "review": "Codex expansion_v8",
            "batch": batch,
            "replaces_v7": gen.digest(old["messages"]),
        },
    )
    check = {"id": key, **private}
    if needs_probe:
        check["review_sha256"] = checks.review_digest(record, check)
    return ds, n, record, check


def prepare(ledger, tok):
    source = base.load_rows(dict(ledger, changes={}), tok, source=prior.OUT, batches={})
    batches = assignments(ledger, shapes(source))
    if not set(ledger["codex_authored"]) <= batches.keys():
        raise ValueError("Unexpected authorship attribution")
    rows = []
    for row in source:
        key = row[2]["id"]
        if key in batches:
            author = "Codex" if key in ledger["codex_authored"] else MODEL
            row = substitute(
                row, ledger["changes"][key], batches[key], tok, author=author
            )
        rows.append(row)
    repeated = {k for group in shapes(rows).values() for k in group} & batches.keys()
    if repeated:
        raise ValueError(
            f"New solutions still have repeated shapes: {sorted(repeated)}"
        )
    return rows, batches


def verify(rows, tok, workers):
    results = audit.run_checks(rows, tok, workers, {})
    issues = {r["id"]: r["issues"] for r in results if r["issues"]}
    if issues or len(results) != len(rows):
        raise ValueError(f"Unresolved validation results: {issues}")
    return results


def export(rows, ledger):
    base.export(
        rows,
        ledger,
        destination=OUT,
        ledger_path=LEDGER,
        scope="Lua diversity review of v7. Assistant conversations unchanged. Supervise the final answer and EOS.",
    )
    for scope in ("expansion_900", "candidates_1000"):
        path = OUT / "lua_sft" / scope / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["model"] = "mixed"
        manifest["models"] = dict(
            Counter(
                r["provenance"]["model"]
                for ds, n, r, _ in rows
                if ds == "lua" and (scope == "candidates_1000" or n > 100)
            )
        )
        gen.atomic(path, json.dumps(manifest, indent=2) + "\n")
        for name in ("candidates.jsonl", "records.jsonl", "checks.jsonl"):
            rel = Path("assistant_sft") / scope / name
            if (OUT / rel).read_bytes() != (prior.OUT / rel).read_bytes():
                raise ValueError(f"Assistant data changed in {rel}")


def report(ledger, rows, results, batches, summary):
    root = OUT / "sft_validation"
    audit.report(rows, results, root / "all", "all")
    expansion = [(ds, n - 100, r, c) for ds, n, r, c in rows if n > 100]
    audit.report(
        expansion,
        [dict(r, line=r["line"] - 100) for r in results if r["line"] > 100],
        root / "expansion",
        "expansion",
    )
    changes = ledger["changes"]
    metrics = summary["datasets"]["lua"]
    lines = [
        "# V8 Lua diversity review",
        "",
        f"Three Luna batches reviewed 130 examples in 48 groups. Replaced {len(changes)} and retained {130 - len(changes)}. All other rows, including the assistant dataset and both pilots, are unchanged.",
        "",
        f"The [new diversity audit](diversity/report.md) found {metrics['repeated_shapes']} repeated Lua solution groups covering {metrics['shape_rows']} rows. None of the replacements belongs to a repeated group. The [full validation](sft_validation/all/report.md) covers all 2,000 examples.",
        "",
        "The [Lua candidates](lua_sft/candidates_1000/candidates.jsonl) and [assistant candidates](assistant_sft/candidates_1000/candidates.jsonl) contain IDs and messages only. Keep private checks and review files out of training.",
        "",
    ]
    for batch in "ABC":
        lines += [
            f"## Batch {batch} · {sum(b == batch for b in batches.values())} replacements",
            "",
        ]
        for label, group in ledger["groups"].items():
            if group["batch"] != batch:
                continue
            kept = [k for k in group["ids"] if k not in changes]
            lines += [
                f"### Group {label} · retained {', '.join(kept)}",
                "",
                group["reason"],
                "",
            ]
            for key in group["ids"]:
                if key in changes:
                    patch = changes[key]
                    lines.append(
                        f"- **{key}** · {patch['topic']} ({patch['difficulty']}) — {patch['reason']}"
                    )
            lines.append("")
    gen.atomic(OUT / "review.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    tok = audit.tokenizer()
    ledger = json.loads(LEDGER.read_text(), object_pairs_hook=gen.unique_keys)
    rows, batches = prepare(ledger, tok)
    for batch in "ABC":
        subset = [row for row in rows if batches.get(row[2]["id"]) == batch]
        print(f"Batch {batch}", flush=True)
        verify(subset, tok, args.workers)
    results = verify(rows, tok, args.workers)
    export(rows, ledger)
    summary = diversity.run(OUT, OUT / "diversity")
    report(ledger, rows, results, batches, summary)
    print(OUT / "review.md")


if __name__ == "__main__":
    main()
