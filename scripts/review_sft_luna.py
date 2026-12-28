"""Prepare private v5 review batches and reconcile independent Luna decisions."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review_v5 as build

ROOT = build.OUT.parent / "sft_luna_v5"


def sections():
    prior = build.sample.excluded_ids() | set(build.sample.NOTES)
    pending = {}
    for ds in ("lua", "assistant"):
        rows = build.audit.read_bundle(build.OUT / f"{ds}_sft" / "expansion_900", ds)
        pending[ds] = [
            {
                "id": r["id"],
                "dataset": ds,
                "intent": r["primary_intent"],
                "line": n + 100,
                "messages": r["messages"],
                "private": c,
            }
            for _, n, r, c in rows
            if r["id"] not in prior
        ]
    lua, ass = pending["lua"], pending["assistant"]
    if (len(prior), len(lua), len(ass)) != (375, 684, 741):
        raise ValueError("Unexpected v5 or prior review coverage")
    return {"a": lua[::2] + ass[:266:2], "b": lua[1::2] + ass[1:266:2], "c": ass[266:]}


def batches(rows):
    group = []
    for r in rows:
        lines = [r["id"] + " " + r["intent"]]
        lines.extend(m["role"][0].upper() + "> " + m["content"] for m in r["messages"])
        lines.extend(
            k + "> " + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            for k, v in r["private"].items()
            if k not in {"id", "model_assessment", "resolution"}
        )
        item = "\n".join(lines) + "\n\n"
        if group and sum(map(len, group)) + len(item) > 20500:
            yield "".join(group)
            group = []
        group.append(item)
    if group:
        yield "".join(group)


def prepare():
    for name, rows in sections().items():
        folder = ROOT / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, chunk in enumerate(batches(rows), 1):
            path = folder / f"{i:02d}.txt"
            if path.exists() and path.read_text() != chunk:
                raise ValueError(f"Stale batch at {path}")
            path.write_text(chunk)
        print(name, len(rows), i, "batches")


DECISIONS = ("Keep", "Prompt", "Answer", "Grader", "Verify")

# Each probe prints the observed v5 behavior. A changed trace requires a new review.
PROBES = {
    "I204": ('print(room_slot({A={}}, "A", 30))', "nil"),
    "I284": (
        'local t=bucket_records({{columns={x=7}}},{"x"}) print(t["7"],t[7]~=nil)',
        "nil\ttrue",
    ),
    "I363": ('print(#overlapping_windows({{name="x",first=4,last=2}},1,5))', "1"),
    "F238": ('print(slice_columns("abc",0,2))', "ab"),
    "E201": ('print(findToken({{}},nil,"missing")~=nil)', "true"),
    "I109": ('print(parse_note_record("a b|C2|0|1") ~= nil)', "true"),
    "F107": (
        'print(select("#", firstNoteAndBeat({notes={"a","b","c"},beats={1,2,3}})))',
        "4",
    ),
    "X114": ('print(formatTag("A12-4",12))', "A12:3\t1\nA12-3\nA12:4\t1"),
    "X124": ("", "grass\t1\tnil"),
    "I139": ('print(parse_record("t|9999999999999999999999|b"))', "t\tnil\tb"),
    "I144": ('local t={} print(bin_count(t,"x"),t.x)', "0\t0"),
    "F142": (
        'print(terrain_or_default(false,"grass"),terrain_or_default(nil,"grass"))',
        "false\tgrass",
    ),
    "I183": ("local ok=pcall(overlapping_windows,{},1,1) print(ok)", "false"),
    "I208": (
        'local old={room="A",start_minute=1} print(insert_event({old},1,"A")[1]==old)',
        "true",
    ),
    "F190": (
        "local b={} print(loan_matches_row({book=b,active=true},{book=b}))",
        "false",
    ),
    "X147": ("", "37\t44\t44"),
    "X159": ("print(teams[1].name,teams[2].name)", "Blues\tReds"),
    "E170": ("print(canLoan({restricted=true},true))", "true"),
    "I259": (
        'print(parse_league_record("R|A|B|999999999999999999999|0").home_points)',
        "nil",
    ),
    "E200": ("print(token_column({}))", "nil"),
    "I304": (
        'local t=split_batches({"aaa","bbb","ccc","ddd"},5) print(#table.concat(t[#t]))',
        "6",
    ),
}


def probe(row):
    key = row["id"]
    extra, expected = PROBES[key]
    text = row["messages"][0 if key.startswith("X") else -1]["content"]
    block = re.search(r"```lua\s*([\s\S]*?)```", text)
    src = (block[1] if block else text) + "\n" + extra
    status, out = build.audit.lua.run_lua(src, build.audit.WASM)
    if status != "ok" or out != expected:
        raise ValueError(f"Recheck {key}: {status} {out!r}")
    return {"extra_lua": extra, "observed": out}


def mutation_check(row):
    """Test assertions against a function that removes the first input item."""
    reference = row["private"]["reference"]
    name = re.search(r"function (\w+)\(", reference)[1]
    wrapper = f"""
local original = {name}
function {name}(...)
  local result = table.pack(original(...))
  local input = ...
  if #input > 0 then table.remove(input, 1) end
  return table.unpack(result, 1, result.n)
end
"""
    tests = row["messages"][-1]["content"]
    run, wasm = build.audit.lua.run_lua, build.audit.WASM
    if run(reference + "\n" + tests, wasm)[0] != "ok":
        raise ValueError(f"Reference failed for {row['id']}")
    status, output = run(reference + wrapper + tests, wasm)
    if status != "error" or "assertion failed" not in output:
        raise ValueError(f"Check mutation results for {row['id']}: {status} {output}")
    return "Reference passed. Assertions caught deletion of first input item."


def read_decisions(path, expected, *, partial=False):
    decisions = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        key, decision, note = line.split("\t")
        if (
            key not in expected
            or key in decisions
            or decision not in DECISIONS
            or not note.strip()
        ):
            raise ValueError(f"Invalid or duplicate decision {path}:{n} {key}")
        decisions[key] = (decision, note)
    if not partial and decisions.keys() != expected:
        raise ValueError(
            f"Missing decisions from {path}: {sorted(expected - decisions.keys())}"
        )
    return decisions


def collect():
    records = []
    for worker, rows in sections().items():
        folder = ROOT / worker
        for i, chunk in enumerate(batches(rows), 1):
            if (folder / f"{i:02d}.txt").read_text() != chunk:
                raise ValueError(
                    f"Source or reviewer batch changed in {folder}, batch {i}"
                )
        decisions = read_decisions(folder / "decisions.tsv", {r["id"] for r in rows})
        for row in rows:
            decision, note = decisions[row["id"]]
            records.append(
                dict(row, reviewer="gpt-6-luna/" + worker, decision=decision, note=note)
            )
    keys = {r["id"] for r in records}
    if len(keys) != 1425 or not PROBES.keys() <= keys:
        raise ValueError("Incomplete or overlapping review")
    checks = ROOT / "rechecks.tsv"
    overrides = read_decisions(checks, keys, partial=True) if checks.exists() else {}
    for r in records:
        if r["id"] in PROBES:
            r["probe"] = probe(r)
        # T188 takes a keyed record rather than an array.
        if (
            r["intent"] == "test"
            and r["id"] != "T188"
            and "mutat" in r["messages"][0]["content"]
        ):
            r["mutation_check"] = mutation_check(r)
        if r["id"] in overrides:
            r["luna_decision"], r["luna_note"] = r["decision"], r["note"]
            r["decision"], r["note"] = overrides[r["id"]]
    return sorted(records, key=lambda r: (r["dataset"] != "lua", r["line"]))


def report(records):
    queue = [r for r in records if r["decision"] != "Keep"]
    original = {
        r["id"] for r in records if r.get("luna_decision", r["decision"]) != "Keep"
    }
    current = {r["id"] for r in queue}
    for name, group in (("review", records), ("queue", queue)):
        build.gen.atomic(
            ROOT / (name + ".jsonl"),
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in group),
        )
    lines = [
        "# Luna review of the remaining v5 expansion examples",
        "",
        "Three GPT-6 Luna reviewers each assessed 475 distinct conversations and their grading material. The 1,425 IDs cover the remainder after excluding 200 reviewed pilots and 375 previously sampled, checked or edited expansion rows. Each ID has one primary decision. Line numbers refer to the cumulative 1,000-row exports.",
        "",
        "These are review recommendations. Training messages and grading files are unchanged. Keep means the reviewer found no material issue. Verify means a concern needs more evidence. Prompt or answer changes can also require grader updates.",
        "",
        "The [complete review](review.jsonl) preserves the original Luna decision and note wherever a second check provided a new assessment. The [queue](queue.jsonl) includes private grading material. Keep both files out of training.",
        "",
        f"Luna flagged {len(original)} IDs. Cross-checking cleared {len(original - current)} and added {len(current - original)}, leaving {len(current)} recommendations. The additional checks included all 39 remaining assistant conversations with follow-ups. Their private criteria omit or misstate the second request. Rows with a separate content issue appear under their primary decision.",
        "",
        f"The second pass examined clarification tasks and follow-up grading, checked individual flags against the source and reproduced {len(PROBES)} Lua findings in the pinned Lua 5.4 worker. The JSONL probe fields record extra code and observed output on v5. These traces show what happened, including incorrect behavior.",
        "",
        f"In {sum('mutation_check' in r for r in records)} Lua test-writing tasks that forbid mutating an input array, the proposed assertions passed on the reference and caught a variant that removed the first input item. This check covers one specific kind of mutation.",
        "",
        "| Dataset or intent | Reviewed | Keep | Prompt | Answer or tests | Grader only | Verify |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def add_counts(label, group):
        counts = Counter(r["decision"] for r in group)
        lines.append(
            f"| {label} | {len(group)} | "
            + " | ".join(str(counts[d]) for d in DECISIONS)
            + " |"
        )

    for ds in ("lua", "assistant"):
        group = [r for r in records if r["dataset"] == ds]
        add_counts(f"**{ds}**", group)
        for intent in sorted({r["intent"] for r in group}):
            add_counts(intent, [r for r in group if r["intent"] == intent])
    add_counts("**Total**", records)
    for decision in DECISIONS[1:]:
        group = [r for r in queue if r["decision"] == decision]
        if group:
            lines.extend(["", f"## {decision} ({len(group)})", ""])
            lines.extend(
                f"- **{r['id']}** · {r['intent']} · line {r['line']} — {r['note']}"
                for r in group
            )
    build.gen.atomic(ROOT / "review.md", "\n".join(lines) + "\n")
    print(lines[-1] if not queue else f"Reviewed {len(records)}, queued {len(queue)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="Write numbered reviewer inputs only"
    )
    if parser.parse_args().prepare:
        prepare()
    else:
        report(collect())
