"""Rebuild the two reviewed expansion bundles and check their cumulative exports offline."""

import argparse
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import export_sft
from scripts import generate_assistant_sft as gen
from scripts import generate_lua_sft as lua
from scripts import validate_sft as audit

LEDGER = gen.ROOT / "data_build/sft_review/expansion_v2.json"
OUT = audit.DATA / "sft_reviewed_v2"
TURNS = {"user": 0, "first_answer": 1, "answer": -1}
BATCHES = {"review": 39, "grader": 131}


def edit(row, patch, tok, *, version="expansion_v2"):
    ds, n, r, c = deepcopy(row)
    for field, index in TURNS.items():
        if field in patch:
            if field == "first_answer" and len(r["messages"]) != 4:
                raise ValueError(f"Missing follow-up at {r['id']}")
            r["messages"][index]["content"] = patch[field]
    for key, value in patch.get("private", {}).items():
        if key == "append_test":
            c["tests"] += "\n" + value
        else:
            c[key] = value
    if c == row[3] and r["messages"] == row[2]["messages"]:
        raise ValueError(f"Empty edit at {r['id']}")
    if "model_assessment" in c:
        c["original_model_assessment"] = c.pop("model_assessment")
    r["tokens"] = gen.measure(r["messages"], tok)
    r["edits"].append(patch["reason"])
    r["review_status"] = "flag_reviewed"
    r["provenance"]["review"] = f"Codex {version}"
    return ds, n, r, c


def load_rows(
    ledger, tok, *, source=audit.DATA, version="expansion_v2", batches=BATCHES
):
    patches = ledger["changes"]
    if Counter(p["batch"] for p in patches.values()) != batches:
        raise ValueError("Incomplete review batches")
    rows = []
    seen = set()
    for ds in ("lua", "assistant"):

        def read(scope, ds=ds):
            name = f"{ds}_sft/{scope}"
            folder = source / name
            if (
                lua.digest((folder / "manifest.json").read_bytes())
                != ledger["manifests"][name]
            ):
                raise ValueError(f"Source manifest changed in {folder}")
            return list(audit.read_bundle(folder, ds))

        full = read("candidates_1000")
        new = read("expansion_900")
        if (
            len(full) != 1000
            or len(new) != 900
            or [r[2:] for r in full[100:]] != [r[2:] for r in new]
        ):
            raise ValueError(f"Expansion and cumulative rows disagree for {ds}")
        for row in full:
            key = row[2]["id"]
            if key in patches:
                if row[1] <= 100:
                    raise ValueError(f"Unexpected pilot edit at {key}")
                row = edit(row, patches[key], tok, version=version)
                seen.add(key)
            rows.append(row)
    if seen != patches.keys() or len({r[2]["id"] for r in rows}) != len(rows):
        raise ValueError("Unknown target or duplicate ID")
    return rows


def reconcile(results, ledger):
    expected = dict(ledger["pilot_findings"])
    expected.update(
        {k: p["expected"] for k, p in ledger["changes"].items() if p.get("expected")}
    )
    actual = {r["id"]: r["issues"] for r in results if r["issues"]}
    different = {
        k
        for k in actual.keys() | expected.keys()
        if actual.get(k) != expected.get(k)
        or any(i["level"] == "fail" for i in actual.get(k, []))
    }
    if different:
        raise ValueError(f"Unexpected validation results at {sorted(different)}")


def export(
    rows,
    ledger,
    *,
    destination=OUT,
    ledger_path=LEDGER,
    scope="Targeted review of flagged expansion rows only. Supervise the last answer and EOS.",
):
    for ds in ("lua", "assistant"):
        folder = destination / f"{ds}_sft"
        folder.mkdir(parents=True, exist_ok=True)
        full = [row for row in rows if row[0] == ds]
        quotas = Counter(r["primary_intent"] for _, _, r, _ in full[:100])
        for name, group in (("expansion_900", full[100:]), ("candidates_1000", full)):
            dest = folder / name
            records = [row[2] for row in group]
            checks = [row[3] for row in group]
            export_sft.write(
                dest,
                records,
                checks,
                quotas,
                len(group) // 100,
                lua.digest(gen.TOKENIZER.read_bytes()),
                ds,
            )
            meta = export_sft.load(dest / "manifest.json")
            meta.update(
                scope=scope,
                source_manifest_sha256=ledger["manifests"][f"{ds}_sft/{name}"],
                review_sha256=lua.digest(ledger_path.read_bytes()),
            )
            gen.atomic(dest / "manifest.json", json.dumps(meta, indent=2) + "\n")
            if [row[2:] for row in audit.read_bundle(dest, ds)] != [
                row[2:] for row in group
            ]:
                raise ValueError(f"Export round trip failed for {dest}")


def write_review(ledger):
    changes = ledger["changes"]
    signals = Counter(
        i["rule"] for p in changes.values() for i in p.get("expected", [])
    )
    revised = sum(bool(p.keys() & TURNS.keys()) for p in changes.values())
    lines = [
        "# Expansion review",
        "",
        f"Reviewed {len(changes)} flagged rows. {revised} have revised conversations and {len(changes) - revised} have private grading edits only.",
        "All 2,000 rows passed mandatory validation. The two original pilots remain unchanged.",
        "The [raw expansion findings](sft_validation/expansion/queue.md) remain visible below as reviewed signals. The [full validation](sft_validation/all/report.md) also includes 12 pre-existing pilot grader notes.",
        "",
        "## Reviewed signals",
        "",
    ]
    lines += [f"- {k} · {v}" for k, v in signals.items()]
    for batch, title in [("review", "Content"), ("grader", "Grading")]:
        for ds, prefix in [("Lua", False), ("General assistant", True)]:
            keys = [
                k
                for k, p in changes.items()
                if p["batch"] == batch and k.startswith("GA-") == prefix
            ]
            lines += [
                "",
                f"## {title} · {ds} ({len(keys)})",
                "",
                "| ID | Original flags | Changes | Reason | Remaining signal |",
                "|---|---|---|---|---|",
            ]
            for k in keys:
                p = changes[k]
                fields = ", ".join(
                    f.replace("_", " ") for f in (*TURNS, "private") if f in p
                )
                remaining = ", ".join(i["rule"] for i in p.get("expected", [])) or "—"
                lines.append(
                    f"| {k} | {', '.join(p['rules'])} | {fields} | {p['reason']} | {remaining} |"
                )
    gen.atomic(OUT / "review.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    ledger = json.loads(LEDGER.read_text(), object_pairs_hook=gen.unique_keys)
    tok = audit.tokenizer()
    rows = load_rows(ledger, tok)
    # Reproduce the original v2 findings with the checks used when it was reviewed.
    results = audit.run_checks(rows, tok, args.workers, {}, contracts=False)
    reconcile(results, ledger)
    export(rows, ledger)
    out = OUT / "sft_validation"
    audit.report(rows, results, out / "all", "all")
    group = [(ds, n - 100, r, c) for ds, n, r, c in rows if n > 100]
    subset = [dict(r, line=r["line"] - 100) for r in results if r["line"] > 100]
    audit.report(group, subset, out / "expansion", "expansion")
    write_review(ledger)
    print(OUT / "review.md")


if __name__ == "__main__":
    main()
