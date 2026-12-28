"""Replay the third quality review against the corrected v4 expansion rows."""

import hashlib
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import apply_sft_review as base
from scripts import apply_sft_review_v3 as third
from scripts import apply_sft_review_v4 as fourth
from scripts import review_sft_sample_v2 as previous
from scripts import validate_sft as audit

REPORT = audit.DATA / "sft_sample_review_v3"
SEED = "hula-review-v3:"


def excluded_ids():
    ids = set(previous.FOLLOWUP)
    ids.update(
        r["id"]
        for r in map(
            json.loads,
            (audit.DATA / "sft_sample_review/review.jsonl").read_text().splitlines(),
        )
    )
    ids.update(row[2]["id"] for row in previous.draw())
    for path in (base.LEDGER, third.LEDGER, fourth.LEDGER):
        ids.update(json.loads(path.read_text())["changes"])
    return ids


def draw():
    excluded = excluded_ids()
    return [
        row
        for ds in ("lua", "assistant")
        for row in previous.sample(ds, excluded, root=fourth.OUT, seed=SEED)
    ]


SAMPLE_HASH = "2a2e5ac926af38a8288477b60d26d91e1da58a993364da1badae22085d1de52b"

PROBES = {
    "E114": """local a,b={enabled=true,beat=4,name="last"},{enabled=true,beat=5,name="late"}
local calls={}
local r=collect_notes({a,b},nil,nil,function(note) calls[#calls+1]=note end)
assert(#calls==1 and calls[1]==a and #r==1 and r[1]=="last")""",
    "E199": r"""assert(formatText({line=0,tokens={"%d",""}})=="0:1 %d\n0:2 ")""",
    "E118": """local n,t=inventory_total({{bin="A",tag="x",count=3},{bin="A",tag="x",count=4},{bin="B",tag="y",count=5}}) assert(n==7 and t==2)""",
    "F247": "local t=table.pack(sensorSample(0,nil)) assert(t.n==2 and t[1]==0 and t[2]==nil)",
    "F214": """for points=2,4 do for rounds=0,1 do for _,active in ipairs({false,true}) do
  local expected=points>=3 and (active or rounds==1)
  assert(can_advance({points=points,active=active,rounds=rounds})==expected)
end end end""",
    "F225": 'local t={"","","a"," ","","b","",""} assert(prune_empty_tokens(t)==t and table.concat(t,",")=="a, ,b")',
    "F202": "local t={{points=0},{points=false},{}} assert(normalize_points(t,7)==t and t[1].points==0 and t[2].points==7 and t[3].points==7)",
    "F194": """for _,hold in ipairs({false,true}) do for _,overdue in ipairs({false,true}) do for _,member in ipairs({false,true}) do
  assert(can_loan({on_hold=hold},{overdue=overdue,member=member})==(member and not hold and not overdue))
end end end""",
    "I272": 'assert(first_bad_round({{team="X",points=0},{team="Y",points=1},{team="X",points=2},{team="Z",points=-1}})==3)',
    "I103": """local a,b=longest_span({{beat=1,velocity=5},{beat=7,velocity=5},{beat=8,velocity=4},{beat=9,velocity=9},{beat=10,velocity=5}},5)
assert(a==1 and b==7 and longest_span({},1)==nil)""",
    "I305": """local t,w={"a","a"},{0,1} local r=zip_tokens(t,w) assert(r[1]~=r[2] and r[1].width==0 and r[2].width==1 and t[1]=="a" and w[1]==0)""",
    "I331": """local r=count_distinct_readings({{device_id=0,reading=-5},{device_id=7,reading=-5},{device_id=0,reading=0},{device_id=0,reading=-5}}) assert(r[0]==2 and r[7]==1)""",
    "I366": """for start=1,8 do
  local paths={}
  for i=1,8 do paths[i]={color="color"..((start+i)%8)} end
  local result=layer_color_counts({{paths=paths}})
  local i=0
  for name,n in pairs(result) do
    i=i+1
    assert(n==1)
    assert(name==paths[i].color,"first-seen order lost")
  end
  assert(i==8)
end""",
    "I246": """local h=histogram({{bookCode=""},{bookCode="A"},{bookCode="a"},{bookCode=""}}) assert(h[""]==2 and h.A==1 and h.a==1)""",
    "I311": """local p,q={device_id=1,value=5},{device_id=2,value=0}
local t={p,q,p,q} local a,b=stable_partition_readings(t,function(r) return r.value>0 end)
assert(a~=b and a~=t and b~=t and #a==2 and #b==2 and a[1]==p and a[2]==p and b[1]==q and b[2]==q and t[2]==q)""",
}

FAULTS = {
    "T162": (
        "for i = 1, #tokens do",
        "for i = 1, #tokens-1 do",
        'assert(firstTokenAtColumn({{text="a",line=1,startColumn=2},{text="b",line=1,startColumn=3}},3)==2)',
    ),
    "T157": (
        'row.team .. "\\0" .. tostring(row.round)',
        "row.team",
        'local r=combine_scores({{team="A",round=1,points=1},{team="A",round=2,points=2}}) assert(#r==2)',
    ),
    "T142": (
        "return loans[i].id",
        "loans[i].code=nil return loans[i].id",
        'local t={{id=2,code="X"}} assert(firstLoanWithCode(t,"X")==2 and t[1].code=="X")',
    ),
}
TRACES = {
    "X110": "2\t8\tnil\n2\tnil\tnil",
    "X163": "1\t3\t2\t3",
    "X146": "1\tB101\tAda",
}


def probe(key, messages, check):
    if key.startswith(("GA-", "C")):
        return "Text review"
    user, answer = (m["content"] for m in messages)

    def run(src):
        return audit.lua.run_lua(src, audit.WASM)

    if key[0] in "PX":
        state, output = run(audit.lua.fenced(user))
        if state != "ok" or output != TRACES.get(key, answer):
            raise ValueError((key, state, output))
        return "Trace confirmed " + repr(output)
    if key in FAULTS:
        old, new, witness = FAULTS[key]
        faulty = check["reference"].replace(old, new, 1)
        for name in ("reference", "alternate"):
            if run(check[name] + "\n" + witness)[0] != "ok":
                raise ValueError((key, "invalid witness"))
        for tests in (witness, answer):
            state, out = run(faulty + "\n" + tests)
            if state == "ok" and tests == answer:
                return "Fault missed"
            if state != "error" or "assertion failed" not in out:
                raise ValueError((key, state, out))
        return "Fault caught"
    code = (
        audit.lua.fenced(answer)
        if audit.lua.answer_format(key) == "sentence_and_code"
        else answer
    )
    state, out = run(code + "\n" + PROBES[key])
    if state == "ok":
        return "Probe passed"
    if key == "I366" and state == "error" and out.endswith("first-seen order lost"):
        return "Probe failed on first-seen iteration order"
    raise ValueError((key, state, out))


NOTES = {
    "C104": (
        "Answer",
        "A note ending at the end of the range can overlap it under either convention. Ask whether a note starting exactly at the range end, or ending at its start, counts. Correct the same mismatch in the rubric.",
    ),
    "E114": (
        "Prompt",
        "The request mentions only the lower limit. The answer and tests exclude enabled notes after the upper limit. Specify both inclusive boundaries and pass the note record to the callback. Put the opening code fence on its own line.",
    ),
    "E199": (
        "Grader",
        "The solution supplies a useful missing-input diagnostic and preserves formatting. The private test insists on an exact string the user never specified. Allow equivalent diagnostics or make the string part of the contract.",
    ),
    "E118": (
        "Prompt",
        "The private tests silently choose A as the default bin. Specify it and clarify whether repeated tags count once or once per matching row. The implementation counts rows.",
    ),
    "X110": (
        "Answer",
        "The opening No contradicts the correct trace that follows. Answer yes. The unparenthesized call supplies 2 and 8, while parentheses reduce it to 2 and the remaining slots are filled with nil.",
    ),
    "X163": (
        "Keep",
        "Execution confirms that the inner line shadows the outer local, while the captured column changes to 3.",
    ),
    "X146": ("Keep", "The nil at index 2 stops ipairs. Only Ada’s loan prints."),
    "F247": (
        "Keep",
        "Preserves both values and exactly two return positions, including a nil device ID.",
    ),
    "F214": (
        "Keep",
        "All 12 combinations of points around the cutoff, activity and rounds satisfy the stated rule.",
    ),
    "F225": (
        "Keep",
        "Removes adjacent empty strings in place and preserves a whitespace-only string.",
    ),
    "F202": (
        "Keep",
        "A nonzero default replaces false and missing values while preserving zero and team order.",
    ),
    "F194": (
        "Prompt",
        "Membership is required by the private tests and implementation but omitted from the stated conditions. Specify membership. Also correct the explanation. Membership can bypass a hold in the original, whereas overdue status alone cannot.",
    ),
    "I272": (
        "Prompt",
        "A string key named team does not guarantee a string value. The code rejects numeric team IDs even with valid points and no duplicate. State that the team value must be a string or remove the extra restriction.",
    ),
    "I103": (
        "Keep",
        "Interpreting a run as consecutive array entries, the code counts matching notes and chooses the earliest tie even when beats have gaps.",
    ),
    "I305": (
        "Keep",
        "Zips to the shorter length, preserving zero widths and independent records for repeated tokens.",
    ),
    "I331": (
        "Keep",
        "Interleaved devices maintain independent counts for repeated negative and zero readings.",
    ),
    "I366": (
        "Answer",
        "Counts are right but a plain Lua table does not guarantee first-seen iteration order. Rotating the input exposed a mismatch. Keep an ordered key list and provide __pairs, then test the traversal order as well as the counts.",
    ),
    "I246": (
        "Keep",
        "Counts case-sensitive book codes independently, including the empty string.",
    ),
    "I311": (
        "Keep",
        "Preserves both groups and the original input when identical record references are repeated.",
    ),
    "P184": ("Keep", "The two outputs are hidden and blue on separate lines."),
    "P102": (
        "Grader",
        "The answer prints 7 then 0 correctly. The rubric says two closures, but addNote, resetTrack and the anonymous getter are three closures sharing beats.",
    ),
    "P182": (
        "Keep",
        "The closures see the same layer. The output reports blue and one change.",
    ),
    "T162": (
        "Keep",
        "Tests catch the supplied last-match fault and an independent fault that skips the final token.",
    ),
    "T157": (
        "Keep",
        "Checks order, duplicate sums, cancellation and separation of rounds. The tests reject grouping by team alone.",
    ),
    "T142": (
        "Answer",
        "The tests accept a lookup that clears the matched record’s code. Assert that codes as well as IDs remain intact, including after a successful search.",
    ),
    "GA-C125": (
        "Prompt",
        "A neutral rescheduling message would work for either recipient. To teach clarification, require a recipient-specific salutation or content that actually depends on the choice.",
    ),
    "GA-K142": (
        "Keep",
        "Two lines, required phrase on the first, and greater growth on the shaded side explains the bend.",
    ),
    "GA-Q106": (
        "Keep",
        "Presents possible mechanisms and a way to collect evidence without overstating what three examples establish.",
    ),
    "GA-Q203": (
        "Keep",
        "Correctly contrasts one box with two boxes and zero boxes for the form.",
    ),
    "GA-Q134": (
        "Keep",
        "Correctly halves three quarters to three eighths of a cup and explains the multiplication.",
    ),
    "GA-Q169": (
        "Keep",
        "Gives a plausible everyday mechanism linking localized stiffness and tearing when the fold is pulled tight.",
    ),
    "GA-E113": ("Keep", "Preserves the entire notice verbatim, including the period."),
    "GA-E106": ("Keep", "The second item is wizard cloak and there is no extra text."),
    "GA-E110": (
        "Prompt",
        "Both ‘Lanterns go stage left’ and ‘stage left before curtain’ are four-word spans describing position. Ask for the last four words before the period to justify the exact target.",
    ),
    "GA-G235": ("Keep", "Two disjoint groups of six cover all twelve slides."),
    "GA-G116": (
        "Keep",
        "The main agenda uses 5 + 25 + 25 + 10 + 20 + 5 = 90 minutes. The optional equal-time variant fits in 80 minutes and could explicitly identify the spare ten minutes.",
    ),
    "GA-G274": (
        "Answer",
        "The opening rules out all options, then identifies a dark slot after Saturday’s 11 pm moonset. Recommend that slot, noting possible cloud cover and that no rain is mentioned. The request does not require cloudless skies.",
    ),
    "GA-G117": (
        "Keep",
        "Reads back all eight words in order over three slash-separated rows.",
    ),
    "GA-G126": (
        "Keep",
        "A saves $15, covers both daily meals and has confirmed cat experience. The answer avoids assuming B’s experience.",
    ),
    "GA-J109": (
        "Keep",
        "Only room changed to Studio C. Title, time and integer seat count are preserved.",
    ),
    "GA-J186": (
        "Keep",
        "Preserves four materials in order with numeric weights and no extra fields.",
    ),
    "GA-J141": (
        "Keep",
        "Contains exactly the service string and integer duration requested.",
    ),
    "GA-M131": (
        "Answer",
        "Both replies use one sentence despite the two-sentence instruction. Separate the arrival and room request. The second-turn rubric should require Saturday at 6 p.m. and the same quiet room away from the lift.",
    ),
    "GA-W157": (
        "Keep",
        "Within 60 words, retains the field change, reseeding, kickoff, jerseys and parking.",
    ),
    "GA-W159": (
        "Answer",
        "For children, ‘the other side’ omits which piece can capture. Specify an opposing pawn next to it, the square passed over and the immediate next move in two short sentences.",
    ),
    "GA-W183": (
        "Keep",
        "Names each actor and preserves all three actions, their timing and the route.",
    ),
    "GA-S188": (
        "Answer",
        "The wind comment says nothing about dampness. The common theme is how weather affected everyday life, including the tipped bin. Update the rubric too.",
    ),
    "GA-S126": (
        "Answer",
        "The answer gives guests a volunteer-only instruction and omits opening details. Give 9:30 in the atrium and signing in before a tour. Clarify the audience in the prompt if those details are mandatory.",
    ),
    "GA-S164": (
        "Keep",
        "Separates confirmed feedback from suggestions and correctly treats the quieter lunch area as a request.",
    ),
    "GA-U117": (
        "Keep",
        "Identifies the missing attachment and requests source text without inventing rules.",
    ),
}


def main():
    rows = draw()
    if (
        hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        != SAMPLE_HASH
    ):
        raise ValueError("Sample changed. Revisit the decisions before replay.")
    results = audit.run_checks(rows, audit.tokenizer(), 6, {})
    records = []
    for (ds, n, r, c), result in zip(rows, results, strict=True):
        k = r["id"]
        if result["issues"]:
            raise ValueError((k, result["issues"]))
        decision, note = NOTES[k]
        evidence = probe(k, r["messages"], c)
        if k == "I366" and not evidence.startswith("Probe failed"):
            raise ValueError("Recheck the first-seen iteration result")
        if k in FAULTS and evidence != (
            "Fault missed" if k == "T142" else "Fault caught"
        ):
            raise ValueError((k, evidence))
        records.append(
            {
                "id": k,
                "dataset": ds,
                "intent": r["primary_intent"],
                "line": n,
                "decision": decision,
                "note": note,
                "probe": evidence,
                "messages": r["messages"],
                "private": c,
            }
        )
    if len(records) != 50 or set(NOTES) != {r["id"] for r in records}:
        raise ValueError("Incomplete review")
    context = [
        "",
        "## Sample and evidence",
        "",
        "Reviewed 25 Lua and 25 general assistant conversations, including one two-turn exchange, across 17 categories. The pool was the two v4 expansions. Exclusions cover the pilots, both earlier samples, the iterator follow-up and all three correction batches. The sample has no overlap with those IDs.",
        "",
        "Each category received at least one slot. The remaining slots follow category shares using largest remainders. Within each category, sort by SHA-256 of `hula-review-v3:` plus the ID. A digest pins the reviewed rows and private checks.",
        "",
        "I ran independent probes on 15 Lua implementations, fixes and edits. Fourteen passed under the interpretations recorded below. I366 failed the traversal-order check. Two of three test-writing replies rejected an additional faulty implementation. Each fault has a separate assertion verified against both valid implementations. All six output and explanation snippets ran. For assistant examples I checked each turn, including three exact extractions and three JSON outputs.",
        "",
        "Each row has one primary decision. A prompt issue can also require a rubric or explanation change. These are proposed edits only. The sample is too small and selectively filtered to estimate overall accuracy.",
    ]
    previous.write_report(records, REPORT, "Third quality sample", context)


if __name__ == "__main__":
    main()
