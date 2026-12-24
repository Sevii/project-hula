"""Replay the reviewed v5 Luna queue, check edit boundaries and export v6 offline."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review as base
from scripts import apply_sft_review_v5 as prior
from scripts import generate_assistant_sft as gen
from scripts import review_sft_luna as luna
from scripts import validate_sft as audit
from scripts.sft_assistant_checks import validate_assistant

LEDGER = base.LEDGER.with_name("expansion_v6.json")
QUEUE = luna.ROOT / "queue.jsonl"
OUT = audit.DATA / "sft_reviewed_v6"
BATCHES = {
    ("lua", "Prompt"): 18,
    ("lua", "Answer"): 29,
    ("assistant", "Prompt"): 8,
    ("assistant", "Answer"): 24,
    ("assistant", "Grader"): 45,
}

# Exercise the same cases that exposed the original bugs. The four X rows
# explain deliberately unchanged snippets, so those outputs must stay the same.
REGRESSIONS = {
    "I204": 'assert(room_slot({A={}}, "A", 30)=="free")',
    "I284": 'local t=bucket_records({{columns={x=7}}},{"x"}) assert(t["7"] and #t["7"]==1 and t[7]==nil)',
    "I363": 'assert(#overlapping_windows({{name="x",first=4,last=2}},1,5)==0)',
    "F238": 'assert(slice_columns("abc",0,2)=="")',
    "E201": 'assert(findToken({{}},nil,"missing")==nil)',
    "I109": 'assert(parse_note_record("a b|C2|0|1")==nil)',
    "F107": 'local t=table.pack(firstNoteAndBeat({notes={"a","b","c"},beats={1,2,3}})) assert(t.n==6 and t[5]=="c" and t[6]==3)',
    "I139": 'assert(parse_record("t|9999999999999999999999|b")==nil)',
    "I144": 'local t={} assert(bin_count(t,"x")==0 and t.x==nil and getmetatable(t)==nil)',
    "F142": 'assert(terrain_or_default(false,"grass")=="grass" and terrain_or_default(nil,"grass")==nil)',
    "I183": "assert(#overlapping_windows({},1,1)==0)",
    "I208": 'local old={room="A",start_minute=1} local t=insert_event({old},1,"A") assert(t[1]~=old and t[2]==old)',
    "F190": "local b={} assert(loan_matches_row({book=b,active=true},{book=b})==true)",
    "E170": "assert(canLoan({restricted=true},true)==false)",
    "I259": 'assert(parse_league_record("R|A|B|999999999999999999999|0")==nil)',
    "E200": "assert(token_column({})==1)",
    "I304": 'local t=split_batches({"aaa","bbb","ccc","ddd"},5) assert(#t==4) for i=1,4 do assert(#t[i]==1 and t[i][1]==string.rep(string.char(96+i),3)) end',
}


def check_scope(old, new, patch, original):
    ds, n, r, c = old
    key = r["id"]
    decision = original["decision"]
    if (
        original["dataset"],
        original["line"],
        original["messages"],
        original["private"],
    ) != (ds, n, r["messages"], c):
        raise ValueError(f"Stale queue at {key}")
    if patch["decision"] != decision or new[2]["id"] != key or new[3]["id"] != key:
        raise ValueError(f"Review identity mismatch at {key}")
    if (
        set(patch) - {"decision", "batch", "reason", "private", *base.TURNS}
        or not patch["reason"].strip()
    ):
        raise ValueError(f"Invalid patch at {key}")
    before, after = r["messages"], new[2]["messages"]
    if decision == "Grader":
        if (
            patch["batch"] != "grader"
            or set(patch) & base.TURNS.keys()
            or before != after
        ):
            raise ValueError(f"Grader-only edit touched messages at {key}")
    else:
        if patch["batch"] != "review" or before == after:
            raise ValueError(f"Missing content edit at {key}")
        if decision == "Prompt" and before[0] == after[0]:
            raise ValueError(f"Prompt unchanged at {key}")
        if decision == "Answer" and before[1::2] == after[1::2]:
            raise ValueError(f"Answer unchanged at {key}")
    if not any(
        c.get(k) != v for k, v in new[3].items() if k != "original_model_assessment"
    ):
        raise ValueError(f"Missing private correction at {key}")


def prepare(tok):
    ledger = json.loads(LEDGER.read_text(), object_pairs_hook=gen.unique_keys)
    if audit.lua.digest(QUEUE.read_bytes()) != ledger["queue_sha256"]:
        raise ValueError("Luna queue changed")
    records = [
        json.loads(s, object_pairs_hook=gen.unique_keys)
        for s in QUEUE.read_text().splitlines()
    ]
    queued = {r["id"]: r for r in records}
    if (
        len(queued) != 124
        or Counter((r["dataset"], r["decision"]) for r in records) != BATCHES
        or queued.keys() != ledger["changes"].keys()
    ):
        raise ValueError("Incomplete or overlapping v6 review batches")
    rows = base.load_rows(
        ledger,
        tok,
        source=prior.OUT,
        version="expansion_v6",
        batches={"review": 79, "grader": 45},
    )
    source = (
        row
        for ds in ("lua", "assistant")
        for row in audit.read_bundle(prior.OUT / f"{ds}_sft" / "candidates_1000", ds)
    )
    for old, new in zip(source, rows, strict=True):
        key = old[2]["id"]
        if key in queued:
            check_scope(old, new, ledger["changes"][key], queued[key])
        elif old != new:
            raise ValueError(f"Unexpected change to {key}")
    return ledger, rows, queued


def replay(rows, queued):
    evidence = {}
    for _, _, r, c in rows:
        k = r["id"]
        if k not in queued:
            continue
        messages = r["messages"]
        if k in luna.PROBES:
            old = luna.probe(queued[k])
            if old != queued[k]["probe"]:
                raise ValueError(f"v5 evidence changed at {k}")
            if k.startswith("X"):
                luna.probe(r)
                evidence[k] = "Explanation trace verified"
            else:
                code = messages[-1]["content"]
                if audit.lua.answer_format(k) == "sentence_and_code":
                    code = audit.lua.fenced(code)
                status, out = audit.lua.run_lua(
                    code + "\n" + REGRESSIONS[k], audit.WASM
                )
                if status != "ok":
                    raise ValueError(f"Regression at {k}: {status} {out}")
                evidence[k] = "Counterexample resolved"
        if r["primary_intent"] == "multi_turn":
            if not all(
                c.get(f) for f in ("requires_revision", "first_checks", "checks")
            ):
                raise ValueError(f"Missing turn checks at {k}")
            gen.check(messages[1]["content"], c["first_checks"])
            gen.check(messages[-1]["content"], c["checks"])
            # Test actual follow-up requirements independently of the duplicate guard.
            stale = dict(r, messages=[*messages[:-1], messages[1]])
            failures = set()
            validate_assistant(
                stale,
                dict(c, requires_revision=False),
                lambda level, rule, *_, seen=failures: seen.add(rule),
                [],
            )
            if not failures.intersection(
                {"declared_rule", "ordered_terms", "shorter_than_first"}
            ):
                raise ValueError(f"Final check accepted the first reply at {k}")
            evidence[k] = "Both turns passed and stale reply rejected"
    if Counter(evidence.values()) != {
        "Explanation trace verified": 4,
        "Counterexample resolved": 17,
        "Both turns passed and stale reply rejected": 39,
    }:
        raise ValueError("Incomplete regression checks")
    return evidence


def report(ledger, rows, results, evidence):
    root = OUT / "sft_validation"
    audit.report(rows, results, root / "all", "all")
    expansion = [(ds, n - 100, r, c) for ds, n, r, c in rows if n > 100]
    audit.report(
        expansion,
        [dict(r, line=r["line"] - 100) for r in results if r["line"] > 100],
        root / "expansion",
        "expansion",
    )
    reviewed = [
        dict(
            r,
            decision=ledger["changes"][r["id"]]["decision"],
            probe=evidence.get(r["id"]),
        )
        for r in results
        if r["id"] in ledger["changes"]
    ]
    gen.atomic(
        OUT / "reviewed.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reviewed),
    )
    lines = [
        "# V6 correction report",
        "",
        "The [v5 queue](../sft_luna_v5/queue.jsonl) contained 124 distinct examples. Changes cover 79 conversations and 45 private graders. The other 1,876 records and grading files match v5 row for row. Both 100-example pilots are unchanged.",
        "",
        "| Dataset | Prompt | Answer or tests | Private only | Unchanged |",
        "|---|---:|---:|---:|---:|",
        "| [Lua](lua_sft/candidates_1000/candidates.jsonl) | 18 | 29 | 0 | 953 |",
        "| [General assistant](assistant_sft/candidates_1000/candidates.jsonl) | 8 | 24 | 45 | 923 |",
        "",
        "Each row counts once under its original review decision. Content edits also update the corresponding private checks. Luna prepared the Lua implementation, assistant content and private grading batches. Codex prepared the remaining Lua changes, integrated the batches and checked the exports.",
        "",
        "All [124 targeted checks](reviewed.jsonl) are clear. The original Lua cases were reproduced on v5. The 17 code counterexamples pass on v6 and the four explanation traces match the reviewed snippets. Both replies pass their own checks on all 39 multi-turn examples. Reusing the first reply fails the final check in every case.",
        "",
        "The [full validation](sft_validation/all/report.md) has no required failures. The earlier 68 expansion findings and 12 pilot notes are unchanged. Automated checks cannot establish semantic correctness for every answer. Use only the candidate messages for training. The ledgers and reports include private grading material.",
        "",
    ]
    for label, kind in (
        ("Lua implementations", "implement"),
        ("Other Lua tasks", "other"),
        ("Assistant content", "assistant"),
        ("Private grading only", "grader"),
    ):
        lines += ["## " + label, ""]
        for k, p in ledger["changes"].items():
            group = (
                "grader"
                if p["batch"] == "grader"
                else "assistant"
                if k.startswith("GA-")
                else "implement"
                if k.startswith("I")
                else "other"
            )
            if group == kind:
                lines.append(f"- **{k}** · {p['decision']} — {p['reason']}")
        lines.append("")
    gen.atomic(OUT / "review.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    tok = audit.tokenizer()
    ledger, rows, queued = prepare(tok)
    evidence = replay(rows, queued)
    results = audit.run_checks(rows, tok, args.workers, {})
    base.reconcile(results, json.loads(base.LEDGER.read_text()))
    if any(r["issues"] for r in results if r["id"] in queued):
        raise ValueError("Outstanding findings in the v6 corrections")
    base.export(rows, ledger, destination=OUT, ledger_path=LEDGER)
    report(ledger, rows, results, evidence)
    print(OUT / "review.md")


if __name__ == "__main__":
    main()
