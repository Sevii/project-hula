"""Reproduce the 120-row expansion review and its independent Lua probes offline."""

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import generate_lua_sft as lua
from scripts.expand_sft import WASM, output

SEED = "hula-review-v1:"
PROBES = {
    "I143": "assert(clampInventoryCount(0,1,0)==nil and clampInventoryCount(-3,-2,-2)==-2)",
    "I162": "local r=rle_encode({false,false,1,false});assert(#r==3 and r[1].count==2 and r[3].value==false)",
    "I334": """local s=split_sensor_batches
local r=s({1,2,3,4,5},{'x','y','z','q','p'},3)
assert(#r==3 and #r[1].readings==2 and #r[2].readings==2 and r[3].device_ids[1]=='p')
assert(#s({},{},0)==0 and not pcall(s,{1},{1},2) and not pcall(s,{},{},-1))""",
    "I199": """local a,b,c=parse_calendar_record("Room 8|00|03")
assert(a=="Room 8" and b==0 and c==3)
for _,s in ipairs({"|2|2","A|-2|1","B|2|0","A|1|2|3"}) do assert(parse_calendar_record(s)==nil) end""",
    "I281": "local t={false,'a',false,'b'};local a,b=stable_partition(t,function(x)return x==false end);assert(#a==2 and b[1]=='a' and b[2]=='b' and t[1]==false)",
    "I142": "local t={{tag='x',count=2,bin='p'},{tag='y',count=0,bin='q'}};local r=mapTags(t,function(a,b,c)return b>0 and a..c end);assert(r[1]=='xp' and r[2]==false and t[2].tag=='y')",
    "I273": "local t={{round=1,team='x',points=4},{round=1,team='y',points=-3}};assert(window_points(t,1,1)==1 and window_points(t,2,1)==0)",
    "I339": r"""assert(normalize_log_line(" \tX\n \tY \t ")=="X\n Y" and normalize_log_line(" \t ")=="")""",
    "I365": "local x={'l','m'};local r=zipLayers(x,{'t'});assert(#r==1 and r[1].color=='t' and #x==2 and #zipLayers({},x)==0)",
    "I320": "local a={reading=-1,device_id=6};local b={reading=-1,device_id=9};assert(better_sensor(a,b) and not better_sensor(b,a) and not better_sensor(a,a))",
    "I201": "assert(range_sum({{room='z',minute=0,minutes=12},{room='x',minute=0,minutes=1}},'z',0,0)==12)",
    "I150": """local t={'a.b.a'}; local r=apply_tag_substitutions(t,{{'.','%1'},{'%1','x'},{'','!'}});assert(r[1]=='axbxa' and t[1]=='a.b.a')""",
    "I227": """local it=make_loan_iterator({{book_code='a'},{book_code='stop'},{book_code='b'}},'stop')
assert(it().book_code=='a' and it()==nil)
assert(it()==nil, 'resumed after stop')""",
    "I198": "local t={{1},{}};local r=copy_calendar_rows(t);r[1][1]=99;assert(t[1][1]==1 and r[2]~=t[2])",
    "I189": r"""local t={"  x\ry\n\t z\v ", " \t"};local a=normalize_terrain_spacing(t);assert(a[1]=="x y z\v" and a[2]=="" and t[2]==" \t")""",
    "I275": "local r=zipRounds({3,5},{-1});assert(#r==1 and r[1].round==3 and r[1].points==-1)",
    "I221": "local a,b=partition_books({'B','C','B'},function(c,i) return c=='B' and i==3 end);assert(#a==1 and b[1]=='B' and b[2]=='C')",
    "I228": "local t={{'x'},{}};local r=copy_shelf_rows(t);r[1][1]='y';assert(t[1][1]=='x' and r[2]~=t[2] and #copy_shelf_rows({})==0)",
    "F118": "assert(trackName('')=='' and trackName('x')=='x')",
    "F217": "assert(team_points({t=-1},'t',12)==-1 and team_points({},'q',false)==false)",
    "F252": "local r=sum_by_device({{device='a',reading=2},{device='b',reading=5},{device='a',reading=-3}});assert(r.a==-1 and r.b==5)",
    "F210": "assert(teamPoints({home={points=0}},'home')==0)",
    "F183": "local l={{code='x',active=true},{code='z',active=false}};local a=active_loans(l);assert(#a==1 and #active_loans({})==0 and active_loans(l)~=a)",
    "F173": "local a,b,c={room=1,start=0,finish=3},{room=1,start=3,finish=5},{room=1,start=2,finish=4};local r=find_room_conflicts({a,b,c});assert(#r==2 and r[1][1]==a and r[2][1]==b and r[2][2]==c)",
    "F280": "local t={paths={{color='red'},{color='red'}}};assert(count_layer_colors({t,t}).red==2)",
    "F170": "local t={room={minute=10,level=2},title='x'};local a=copyCalendarRow(t);a.room.minute=9;assert(t.room.minute==10 and a.room.level==2 and a.title=='x')",
    "F228": "local r=invert_token_map({ab=2,c=0});assert(r[0]=='c' and r[2]=='ab')",
    "F146": "local i,j=findTerrain('a%[b','%[');assert(i==2 and j==3)",
    "F260": "assert(count_readings({{device='a',value=1},{device='a',value=1},{device='b',value=1}})==2)",
    "F206": "assert(not has_team({'ABC'},'A.C') and has_team({'['},'[') and not has_team({'aa'},'a'))",
    "E191": "local t={'a','bb','cc'};assert(#wrap_tokens(t,4,0)==0 and wrap_tokens(t,4,2)[1]=='a bb' and #wrap_tokens(t,4)==2)",
    "E154": "assert(schedule_event('A',0,'z')=='A@0:z' and schedule_event('A',nil,'z')=='missing minute offset')",
    "E111": "local t={name='bass'}; assert(findTrack({t},false,function() return false end)==t,'false key lost')",
    "E150": "local t={room='A',minute=2,title='Demo'};local r=move_event(t,'B',0);assert(r~=t and t.room=='A' and r.minute==0);assert(r.title=='Demo','lost title')",
    "E126": "local a={tag='a',bin=false,count=2};assert(find_stock({a},false,function(r)return r.bin end)==a and find_stock({a},'a')==a)",
    "E186": "local a={team='t'};local r,i=findTeam({a,a},false,function()return false end);assert(r==a and i==1 and findTeam({a},'t')==a)",
    "E137": "local row={'a','b','a'};assert(findTerrain(row,'a',2)==3 and findTerrain(row,'a')==1 and findTerrain(row,'a',4)==nil)",
    "E164": "local a={code='Ab'};assert(find_book({a},'ab',true)==a and find_book({a},'ab')==nil)",
    "E220": "local a=filterReadings({-3,0,1});assert(#a==2 and a[1][2]==2 and a[2][2]==3)",
    "X189": "assert(layers[1].color=='blue' and layers[2].path=='a' and layers[3].path=='b')",
    "X109": "assert(notes[1].track=='bass' and notes[1].start==2 and notes[2].track=='lead' and notes[3].start==4)",
}
# Inject one independently chosen fault into each reference. A good test should fail.
FAULTS = {
    "T178": "if enabled~=nil and type(enabled)~='boolean' then return enabled end",
    "T124": "if old=='' then return '' end",
    "T136": "local seen={};for _,v in ipairs(events) do if seen[v.minute] then return v.minute end;seen[v.minute]=true end",
    "T180": "if #readings==0 then return 1 end",
    "T127": "if #entries==0 then return {false} end",
    "T189": "if #layers>size and #layers%size~=0 then return {} end",
}
OUTPUT = {
    "X189": "",
    "X109": "",
    "X142": "Lua\tnil",
    "X132": "Hall\tnil",
    "X130": "2\t1",
    "X186": "outline\nfill",
}

# Separate follow-up on the rest of the iterator family. I197 is a filter,
# so it should skip a disqualified event and continue.
FOLLOWUP = {
    "I107": "make_note_iter({{beat=1},{beat=3},{beat=2}},2)",
    "I137": "makeTagIterator({'a','b','c'},{1,0,1},{1,2,3})",
    "I167": "makeTileIterator({{'a','b','a'}},{a={},b={halt=true}},'halt')",
    "I197": "makeEventIterator({{room='a',minute=2},{room='a',minute=0}},'a',1)",
    "I257": "make_round_iterator({1,4,2},3)",
    "I287": "nextToken({'a','STOP','b'},'STOP')",
    "I317": "sensor_iter({1,8,2},{'a','b','c'},4)",
    "I347": "makeLayerIterator({{name='one',label='a'},{name='two',label='b'},{name='three',label='a'}},'b')",
}


def check_iterators():
    results = {}
    for line in (output("lua") / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = r["id"]
        if k not in FOLLOWUP:
            continue
        code = r["messages"][1]["content"] + "\nlocal it=" + FOLLOWUP[k]
        code += "\nassert(it()~=nil and it()==nil)\nprint(it()==nil)"
        status, out = lua.run_lua(code, WASM)
        assert status == "ok" and out in ("true", "false"), (k, status, out)
        results[k] = "stays nil" if out == "true" else "resumes"
    assert set(results) == set(FOLLOWUP)
    return results


def sample(ds):
    path = output(ds)
    meta = json.loads((path / "manifest.json").read_text())
    groups = defaultdict(list)

    def load(name):
        data = (path / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == meta["sha256"][name]
        return [json.loads(line) for line in data.splitlines()]

    checks = {r["id"]: r for r in load("checks.jsonl")}
    for line, r in enumerate(load("records.jsonl"), 1):
        groups[r["primary_intent"]].append((line, r))
    for group in groups.values():

        def rank(pair):
            return hashlib.sha256((SEED + pair[1]["id"]).encode()).digest()

        for line, r in sorted(group, key=rank)[: len(group) // 15]:
            yield line, r, checks[r["id"]]


def probe(key, messages, check):
    user, answer = [m["content"] for m in messages]
    if key.startswith("C"):
        return "text"
    row = {**check, "user": user, "assistant": answer}
    if key.startswith("X"):
        status, out = lua.run_lua(lua.fenced(user) + "\n" + PROBES.get(key, ""), WASM)
        assert status == "ok" and out == OUTPUT[key], key
        return "snippet confirmed"
    assert lua.verify(key, row, WASM) == "passed"
    if key.startswith("P"):
        return "trace confirmed"
    if key.startswith("T"):
        src = check["reference"] + "\n"
        match = re.search(r"function\s+(\w+)\s*\([^)]*\)", check["reference"])
        assert match
        name = match.group(1)
        args = match[0].split("(")[1][:-1]
        src += (
            f"local previous={name}\n{match[0]}\n{FAULTS[key]}\nreturn previous({args})\nend\n"
            + answer
        )
        status, out = lua.run_lua(src, WASM)
        if status == "ok":
            return "fault missed"
        assert status == "error" and "assert" in out, (key, status, out)
        return "fault caught"
    src = (
        lua.fenced(answer) if lua.answer_format(key) == "sentence_and_code" else answer
    )
    status, out = lua.run_lua(src + "\n" + PROBES[key], WASM)
    if status == "ok":
        return "probe passed"
    assert status == "error" and any(
        note in out for note in ["lost title", "resumed after stop", "false key lost"]
    ), (key, status, out)
    return "probe failed"


def main():
    from scripts.generate_assistant_sft import check as check_answer

    root = Path(__file__).resolve().parents[1]
    notes = (root / "docs/reviews/sft_sample_review.md").read_text()
    decisions = {
        k: (decision, reason)
        for k, decision, reason in re.findall(
            r"^\| ((?:GA-)?[A-Z]\d{3}) \| (Answer|Prompt|Grader) \| (.*) \|$",
            notes,
            re.MULTILINE,
        )
    }
    rows = []
    for dataset in ("lua", "assistant"):
        for line, r, check in sample(dataset):
            k = r["id"]
            decision, note = decisions.pop(k, ("Keep", ""))
            if dataset == "lua":
                result = probe(k, r["messages"], check)
            else:
                check_answer(r["messages"][-1]["content"], check["checks"])
                result = {"extraction": "exact match", "json": "JSON matched"}.get(
                    r["primary_intent"], "text"
                )
            rows.append(
                {
                    "id": k,
                    "dataset": dataset,
                    "intent": r["primary_intent"],
                    "line": line,
                    "decision": decision,
                    "note": note,
                    "probe": result,
                    "messages": r["messages"],
                    "screen": check["model_assessment"],
                }
            )
    assert not decisions and len(rows) == 120
    print("Additional iterator probes", check_iterators())
    print(Counter(row["probe"] for row in rows))
    print(Counter(row["screen"] for row in rows))
    print(Counter((row["dataset"], row["decision"]) for row in rows))
    out = root / "data/sft_sample_review"
    out.mkdir(exist_ok=True)
    text = [
        "# 120 conversations from the SFT expansions",
        "Rows needing edits appear first, followed by grading notes and retained examples. Line numbers refer to the respective expansion_900/candidates.jsonl file.",
    ]
    for row in sorted(
        rows,
        key=lambda r: (
            ["Answer", "Prompt", "Grader", "Keep"].index(r["decision"]),
            r["dataset"],
            r["intent"],
            r["id"],
        ),
    ):
        text.append(
            f"## {row['id']} · {row['decision']}\n\n{row['dataset'].title()} · {row['intent'].replace('_', ' ')} · line {row['line']} · {row['probe']}"
        )
        if row["note"]:
            text.append("**Review**\n\n" + row["note"])
        for m in row["messages"]:
            role = m["role"].title()
            text.append(f"**{role}**\n\n````text\n{m['content']}\n````")
    lua.atomic(out / "sample.md", "\n\n".join(text) + "\n")
    lua.atomic(
        out / "review.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )


if __name__ == "__main__":
    main()
