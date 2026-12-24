"""Replay the second, disjoint SFT quality sample and its independent Lua checks."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import validate_sft as audit
from scripts.apply_sft_review import LEDGER, OUT
from scripts.review_sft_sample import FOLLOWUP

SAMPLE_HASH = "387a61db136d89739ac7dcf876a25189861c02b1c10d114c95afa902fa336efa"
REPORT = audit.DATA / "sft_sample_review_v2"


def sample(ds, excluded, *, root=OUT, seed="hula-review-v2:"):
    groups = defaultdict(list)
    for row in audit.read_bundle(root / f"{ds}_sft" / "expansion_900", ds):
        r = row[2]
        if r["id"] not in excluded:
            groups[r["primary_intent"]].append(row)
    total = sum(map(len, groups.values()))
    weights = {k: len(g) * 25 / total for k, g in groups.items()}
    counts = {k: max(1, int(w)) for k, w in weights.items()}
    for k in sorted(groups, key=lambda k: (counts[k] - weights[k], k))[
        : 25 - sum(counts.values())
    ]:
        counts[k] += 1

    def rank(row):
        return hashlib.sha256((seed + row[2]["id"]).encode()).digest()

    for k in sorted(groups):
        yield from sorted(groups[k], key=rank)[: counts[k]]


def draw():
    previous = audit.DATA / "sft_sample_review/review.jsonl"
    excluded = {r["id"] for r in map(json.loads, previous.read_text().splitlines())}
    excluded.update(json.loads(LEDGER.read_text())["changes"])
    excluded.update(FOLLOWUP)
    rows = [row for ds in ("lua", "assistant") for row in sample(ds, excluded)]
    if (
        hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        != SAMPLE_HASH
    ):
        raise ValueError(
            "Sample changed. Review the new contents before reusing these decisions."
        )
    return rows


# Probes are separate from the training examples and the supplied tests.
PROBES = {
    "E142": """local t={"sand"} t[4]="rock"
assert(terrain_at({t},1,4,"water")=="rock","missing populated column")""",
    "E212": """local t={{deviceId="x",reading=-4},{deviceId="x",reading=-4}}
local a=activeDevices(t,-4,2)
assert(#a==1 and a[1]=="x" and #activeDevices(t,-4)==2 and t[2].reading==-4)""",
    "E159": """local a,b={room="X",minute=0},{room="X",minute=0}
local seen={}
assert(runCalendar({a,{room="Y",minute=0},b},{X=true},0,0,function(e,n) seen[n]=e end)==2)
assert(seen[1]==a and seen[2]==b)""",
    "F203": 'local a=newPointsTable({"insert","sort"}) local b=newPointsTable({"sort"}) assert(a~=b and b.insert==nil and type(table.sort)=="function")',
    "F240": 'local a=count_tokens("a.b",{"a.","a.","a+b","a%b","["}) assert(a["a."]==1 and a["a+b"]==nil and a["a%b"]==nil and a["["]==nil)',
    "F157": 'assert(terrain_at({[3]={[2]="sea"}},3,2)=="sea" and terrain_at({},1,2)==nil)',
    "F232": 'local r=format_lines({{line=1,width=3},{line=2,width=2},{line=1,width=4}}) assert(r[1]==7 and r[2]==2,"lost earlier widths")',
    "F127": """assert(select("#",locate_product(function(x) return x,nil,nil end,1))==3)
assert(select("#",locate_product(function() end,1))==0)""",
    "I111": 'assert(sum_selected_notes({{beat=1,track="x",value=-4},{beat=1,track="y",value=6}},1,1,{x=true,y=false})==-4)',
    "I362": 'assert(first_bad_layer({{paths=0,color="x"},{paths="1",color="y"},{paths=-1}})==2 and first_bad_layer({{paths=1}})==1)',
    "I138": 'local t={{"a", bin="B2", count=0}} local r=copy_inventory_rows(t) assert(r[1]~=t[1] and r[1].bin=="B2" and r[1].count==0,"lost named fields")',
    "I122": "assert(first_bad_note({{beat=-3,duration=1},{beat=-4,duration=1},{beat=1,duration=-2}})==2)",
    "I341": """local a,b,c,d={},{},{},{} local t={a,b,c,d} local i=0
local r=partition_paths(t,function(x) i=i+1 assert(x==t[i]) return ({[1]=false,[2]=0,[4]=""})[i] end)
assert(i==4 and r.kept[1]==b and r.kept[2]==d and r.dropped[1]==a and r.dropped[2]==c and t[1]==a)""",
    "I161": "local t={false,0,false,1} local a,b=partition_rows(t,function(x) return x~=false end) assert(a[1]==0 and a[2]==1 and #b==2 and b[1]==false and t[1]==false)",
    "I335": 'local a=zipSensorLogs({"x","x"},{0,-1}) assert(a[1]~=a[2] and a[1].reading==0 and a[2].reading==-1 and #zipSensorLogs({"y"},{})==0)',
}
FAULTS = {
    "T140": (
        "if predicate(values[i]) then",
        "if predicate(values[i]) == true then",
        "assert(countMatching({1}, function() return 0 end)==1)",
    ),
    "T132": (
        "event.room == room and ",
        "",
        'assert(first_available_event({{room="B",start=1,finish=2,open=true}},"A",0,3)==nil)',
    ),
    "T147": (
        "local totals = {}",
        "local totals = counts",
        'local a={{code="A",count=1}} local r=sum_loans(a) assert(r~=a and a.A==nil and r[1]==nil)',
    ),
}


def run(source):
    state, out = audit.lua.run_lua(source, audit.WASM)
    if state == "ok":
        return out
    if state == "error" and (
        "assertion failed" in out
        or any(
            out.endswith(x)
            for x in (
                "missing populated column",
                "lost earlier widths",
                "lost named fields",
            )
        )
    ):
        return out
    raise ValueError((state, out))


def probe(key, ms, c):
    user, answer = ms[0]["content"], ms[-1]["content"]
    if key.startswith(("GA-", "C")):
        return "Text review"
    if key[0] in "PX":
        s = audit.lua.fenced(user)
        if key == "X179":
            s += "\nfor i,r in ipairs(readings) do print(r.deviceId,r.value) end"
        return ("Instrumented order " if key == "X179" else "Output ") + repr(run(s))
    if key in FAULTS:
        old, new, witness = FAULTS[key]
        ref = c["reference"]
        changed = ref.replace(old, new, 1)
        for correct in (ref, c["alternate"]):
            if run(correct + "\n" + witness):
                raise ValueError(key)
        if "assertion failed" not in run(changed + "\n" + witness):
            raise ValueError(key)
        return (
            "Fault caught"
            if "assertion failed" in run(changed + "\n" + answer)
            else "Fault missed"
        )
    source = (
        audit.lua.fenced(answer)
        if audit.lua.answer_format(key) == "sentence_and_code"
        else answer
    )
    return run(source + "\n" + PROBES[key]) or "Probe passed"


NOTES = {
    "C121": (
        "Prompt",
        "The values are borrower names, yet the function needs status fields and a way to identify overdue loans. Supply records with due dates, a cutoff and a status field. Leave only the in-place versus copy decision open.",
    ),
    "E142": (
        "Prompt",
        "The fixture allows holes but never defines row width. On the pinned worker, setting column 4 after column 1 leaves the length at 1 and the code hides column 4. Specify widths for sparse rows and update the solution, or require dense rows and replace the sparse fixture.",
    ),
    "E212": (
        "Keep",
        "The optional start index, negative threshold, inclusive equality and repeated IDs work together.",
    ),
    "E159": (
        "Prompt",
        "The hidden test requires onEvent(event, count) with a one-based count of accepted events. The request only specifies when to call it. State the two arguments or relax the grader.",
    ),
    "X118": (
        "Answer",
        "The error string includes the source and line number. Say that pcall returns false and an error ending in missing bin, usually prefixed by the location. Correct the rubric too.",
    ),
    "X179": (
        "Keep",
        "The worker reversed the equal-ID readings. The explanation correctly separates ascending order from stability and suggests an original-index tie-breaker.",
    ),
    "X112": (
        "Keep",
        "Both fields exist directly. The output is 7 and 15 and the explanation correctly distinguishes rawget from normal lookup.",
    ),
    "F203": (
        "Keep",
        "Independent tables are returned even for names that collide with standard table functions.",
    ),
    "F240": (
        "Keep",
        "Repeated tokens receive one count and literal punctuation is handled without Lua pattern matching.",
    ),
    "F157": (
        "Keep",
        "Missing rows and columns return nil. Existing sparse coordinates still resolve.",
    ),
    "F232": (
        "Answer",
        "For line numbers 1, 2, 1 and widths 3, 2, 4 the first line ends at 4 instead of 7. Accumulate by line key, or explicitly require grouped input if that is the intended contract.",
    ),
    "F127": (
        "Grader",
        "The answer forwards every result correctly. Multiple assignment pads missing values with nil. Use select('#', ...) to distinguish three results ending in two nils from one result, and test a lookup returning no results.",
    ),
    "I111": (
        "Prompt",
        "The request calls track an integer but the selection map and examples use names. Specify integer beat and value fields and a string track.",
    ),
    "I362": (
        "Keep",
        "Rejects nonnumeric paths, missing colors and decreasing paths. Equal nonnegative counts remain valid.",
    ),
    "I138": (
        "Answer",
        "The numeric loop loses named fields such as bin and count. Use pairs for a shallow row copy or explicitly limit rows to dense sequences.",
    ),
    "I122": (
        "Keep",
        "Returns the first violation, including decreasing beats before a later invalid duration.",
    ),
    "I341": (
        "Keep",
        "Calls the predicate in order once per record, preserves identity and treats zero and the empty string as truthy.",
    ),
    "I161": (
        "Keep",
        "Preserves order and false values across the two return arrays without changing the input.",
    ),
    "I335": (
        "Keep",
        "Repeated device IDs produce separate records. Zero and negative readings and an empty second input work.",
    ),
    "P134": (
        "Keep",
        "Output matches Lua truthiness for zero and short-circuit behavior for false.",
    ),
    "P170": (
        "Keep",
        "The trace correctly skips the nil hole and retains the later fields in order.",
    ),
    "P169": (
        "Keep",
        "Inserting at position two and removing the last token leaves two entries with token second.",
    ),
    "T140": (
        "Answer",
        "The tests accept a function counting only literal true. Add a predicate that returns 0, which is truthy in Lua.",
    ),
    "T132": (
        "Keep",
        "The assertions catch an implementation that ignores the room and cover both touching endpoints and first-match priority.",
    ),
    "T147": (
        "Answer",
        "The assertions accept writing totals directly into the input array. Check that the output is distinct, has no array entries and leaves the input free of added code keys.",
    ),
    "GA-C116": (
        "Keep",
        "Asks for the missing sailing times without inventing a timetable.",
    ),
    "GA-K120": (
        "Keep",
        "One sentence under 25 words includes Gate B, 6:40 and please and omits the forbidden apology.",
    ),
    "GA-Q155": (
        "Keep",
        "Provides plausible confounding factors without asserting which happened or drawing conclusions from two bags.",
    ),
    "GA-Q198": (
        "Keep",
        "The watering analogy conveys the value of regular check-ins and addressing questions early.",
    ),
    "GA-Q159": (
        "Keep",
        "The stops last 20, 75 and 50 minutes respectively. The castle is longest.",
    ),
    "GA-Q111": (
        "Keep",
        "The grid explanation and outdoor portrait example are accurate and concrete.",
    ),
    "GA-E107": (
        "Keep",
        "C3 is the only short mystery. The response contains the ID alone.",
    ),
    "GA-E171": (
        "Keep",
        "0047 is exactly four characters and preserves both leading zeros.",
    ),
    "GA-E156": ("Keep", "The second list item is board."),
    "GA-G224": (
        "Keep",
        "Three short labels distinguish waiting, active and completed print jobs.",
    ),
    "GA-G273": (
        "Keep",
        "Each title fits a different exhibit theme and the wording varies.",
    ),
    "GA-G192": (
        "Keep",
        "Six books total 15 cm. Dividing by 2.54 rounds to 5.9 inches.",
    ),
    "GA-G135": (
        "Answer",
        "The answer assigns extras to the shelf wiper and then suggests the opposite. Give each person four glue sticks. Split tape 3/3/2 and markers 1/1/2, then divide the shelves into thirds. Each person handles eight items.",
    ),
    "GA-G261": (
        "Keep",
        "Respects all four dependencies and assigns the truck to collection.",
    ),
    "GA-J106": (
        "Keep",
        "The single rehearsal array preserves the four items in order and retains the quoted title.",
    ),
    "GA-J120": (
        "Keep",
        "The shelf code is the string 007 with both leading zeros preserved.",
    ),
    "GA-J147": ("Keep", "All three labels and integer counts match the request."),
    "GA-M120": (
        "Answer",
        "At 12 sticks per week, 13 cover one full week. The proposed six-pair fallback still costs £61.20 with 144 sticks. At the stated prices five shared pairs, 144 sticks and three packs cost £59.70. First buy five pairs, one pack and 24 sticks for £17.70. Update the rubric to cover the £25 follow-up and avoid assuming next week's funds.",
    ),
    "GA-W140": (
        "Keep",
        "Preserves the tentative repair time, unconfirmed part, affected floors and noon update within the word limit.",
    ),
    "GA-W125": (
        "Keep",
        "A cheerful invitation retains the date, hours, venue, free cookies and story corner.",
    ),
    "GA-W170": (
        "Answer",
        "The last sentence commits the office to a future update that the source never promised. Delete it to preserve the requested uncertainty.",
    ),
    "GA-S109": (
        "Keep",
        "Covers joining late, no partner or catch-up, shoes, water and the session structure.",
    ),
    "GA-S167": (
        "Answer",
        "Only the disagreement was requested. Remove the second sentence about the outcome and mockups. Retain green for brand consistency versus orange for contrast.",
    ),
    "GA-S174": (
        "Keep",
        "Separates confirmed and tentative invites and explicitly identifies the unscheduled poetry idea.",
    ),
    "GA-U131": (
        "Answer",
        "The caution about causation is sound. April 30 to May 16 is 16 days. Use the dates alone or say just over two weeks. A concise handoff could read ‘The pilot finished May 16 against an April 30 target. Vendor training also ran late.’",
    ),
}


def main():
    rows = draw()
    # Reproduce the original sample prior to the v3 contract checks.
    results = audit.run_checks(rows, audit.tokenizer(), 6, {}, contracts=False)
    records = []
    for (ds, line, r, c), result in zip(rows, results, strict=True):
        k = r["id"]
        if result["issues"]:
            raise ValueError((k, result["issues"]))
        decision, note = NOTES[k]
        records.append(
            {
                "id": k,
                "dataset": ds,
                "line": line,
                "intent": r["primary_intent"],
                "decision": decision,
                "note": note,
                "probe": probe(k, r["messages"], c),
                "messages": r["messages"],
                "private": c,
            }
        )
    if set(NOTES) != {r["id"] for r in records}:
        raise ValueError("Incomplete review")
    context = [
        "",
        "## How to read the results",
        "",
        "These are 25 Lua and 25 general assistant conversations covering all 17 categories. The pool contains 744 Lua and 792 assistant rows after excluding the pilots, the earlier 120-row sample, eight iterator checks and the 170-row review queue. Exclusions overlap.",
        "",
        "Within each dataset, each category gets at least one slot. Remaining slots follow category shares using largest remainders. Within a category, rank IDs by SHA-256 of `hula-review-v2:` plus the ID. The replay script checks a digest of the complete sample before applying the recorded judgments.",
        "",
        "Three of 15 additional Lua implementation, edit and fix probes exposed assumptions about sparse columns, named fields or grouped input. These are reasons to clarify the contract or generalize the code. Two of three test-writing replies missed an injected fault. The extra assertions distinguish each fault from both valid implementations.",
        "",
        "All three output predictions matched. The three explanation snippets ran, with extra instrumentation to display the ordering in X179. On the assistant side all three extraction targets and all three JSON values matched. The five suggested answer revisions include precision and scope improvements as well as substantive errors.",
        "",
        "These are recommendations for this sample only. The selection excludes earlier findings and cannot estimate the defect rate of the entire corpus.",
    ]
    write_report(records, REPORT, "Second quality sample", context)


def write_report(records, folder, title, context):
    queue = [r for r in records if r["decision"] != "Keep"]
    folder.mkdir(exist_ok=True)
    for name, group in (("review", records), ("queue", queue)):
        audit.gen.atomic(
            folder / f"{name}.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in group),
        )
    lines = [
        "# " + title,
        "",
        "All 50 conversations passed the original checks. These are independent review recommendations. Private checks and notes are excluded from the training exports.",
        "",
        "| Dataset | Keep | Prompt | Answer or tests | Grader only |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in ("lua", "assistant", "total"):
        counts = Counter(
            r["decision"] for r in records if label == "total" or r["dataset"] == label
        )
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(str(counts[x]) for x in ["Keep", "Prompt", "Answer", "Grader"])
            + " |"
        )
    lines += context
    lines += ["", "## Proposed changes", ""] + [
        f"- [{r['id']}](#{r['id'].lower()}) · {r['decision']} — {r['note']}"
        for r in queue
    ]
    for r in records:
        lines += [
            "",
            f"## {r['id']}",
            "",
            f"{r['intent']} · expansion line {r['line']} · **{r['decision']}**",
            "",
            r["note"],
            "",
            r["probe"],
            "",
        ]
        for msg in r["messages"]:
            lines += [f"**{msg['role']}**", "", "````text", msg["content"], "````", ""]
        lines += [
            "**Private grading material**",
            "",
            "````json",
            json.dumps(r["private"], ensure_ascii=False, indent=2),
            "````",
        ]
    audit.gen.atomic(folder / "sample.md", "\n".join(lines) + "\n")
    print("\n".join(lines[:9]))
    print(folder / "sample.md")


if __name__ == "__main__":
    main()
