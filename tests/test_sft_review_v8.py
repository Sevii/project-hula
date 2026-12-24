"""Check that the v8 replacements respect the original review and Lua fixtures."""

import json
from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import apply_sft_review_v8 as build


def ledger():
    return json.loads(build.LEDGER.read_text(), object_pairs_hook=build.gen.unique_keys)


def test_full_review_and_patch_coverage():
    data = ledger()
    original = {key: g["ids"] for key, g in data["groups"].items()}
    reviewed = [k for group in original.values() for k in group]
    assert len(set(reviewed)) == len(reviewed) == 130
    assert Counter(g["batch"] for g in data["groups"].values()) == {
        "A": 16,
        "B": 16,
        "C": 16,
    }
    assert set(build.assignments(data, original).values()) == set("ABC")
    for key, change in data["changes"].items():
        assert int(key[1:]) > 100
        assert change["reason"].strip() and change["private"]["focus"].strip()
        assert ("replacement_probe" in change["private"]) == (
            key in build.checks.reviewed.PROBES
        )
        build.lua.validate(
            key, {**change, **change["private"], "assistant": change["answer"]}
        )


def test_reject_partial_review_and_out_of_scope_edits():
    data = ledger()
    original = {key: g["ids"] for key, g in data["groups"].items()}
    data["changes"]["GA-G101"] = {}
    with pytest.raises(ValueError, match="outside"):
        build.assignments(data, original)
    del data["changes"]["GA-G101"]
    data["groups"].popitem()
    with pytest.raises(ValueError, match="48 v7"):
        build.assignments(data, original)


@pytest.mark.skipif(
    not (build.prior.OUT / "lua_sft").exists() or not build.audit.WASM.exists(),
    reason="Requires v7 bundles and Lua worker",
)
def test_only_reviewed_changes_and_bound_probes():
    data = ledger()
    rows, batches = build.prepare(data, build.audit.tokenizer())
    source = (
        r
        for ds in ("lua", "assistant")
        for r in build.audit.read_bundle(
            build.prior.OUT / f"{ds}_sft" / "candidates_1000", ds
        )
    )
    independent = 0
    for old, new in zip(source, rows, strict=True):
        ds, n, r, c = new
        key = r["id"]
        if key not in batches:
            assert new == old
            continue
        assert ds == "lua" and n > 100
        for k in (
            "id",
            "split",
            "primary_intent",
            "output_format",
            "check_id",
            "runtime",
        ):
            assert r[k] == old[2][k]
        assert r["provenance"]["replaces_v7"] == build.gen.digest(old[2]["messages"])
        assert r["family_id"] != old[2]["family_id"] and c != old[3]
        if key not in build.checks.reviewed.PROBES:
            continue
        independent += 1
        assert build.checks.review_digest(r, c) == c["review_sha256"]
        issues = []
        build.checks.validate_lua(
            r,
            {**c, "replacement_probe": "assert(true)"},
            build.audit.WASM,
            lambda *args, issues=issues: issues.append(args),
            [],
        )
        assert issues[0][1] == "stale_review"
    assert independent > 0


@pytest.mark.skipif(not build.audit.WASM.exists(), reason="Requires pinned Lua worker")
def test_format_round_trips_and_small_grid():
    changes = ledger()["changes"]
    code = "\n".join(
        changes[k]["answer"] for k in ("I316", "I346", "I161", "I311", "I271")
    )
    tests = """
for byte=0,255 do
  local s=string.char(byte)
  assert(decode_query_value(percent_encode_bytes(s)) == s)
  local frames=decode_tokens(encode_tokens({"",s,":",s.."123"}))
  assert(#frames==4 and frames[1]=="" and frames[2]==s and frames[3]==":" and frames[4]==s.."123")
end
for x=-6,6 do
  for y=-6,6 do
    local points=grid_line(0,0,x,y)
    local n=math.max(math.abs(x),math.abs(y))
    assert(#points==n+1 and points[1].x==0 and points[1].y==0)
    for i=1,n do
      local p=points[i+1]
      assert(math.abs(p.x-i*x/n)<=0.5 and math.abs(p.y-i*y/n)<=0.5)
    end
    assert(points[n+1].x==x and points[n+1].y==y)
  end
end
"""
    assert build.lua.run_lua(code + "\n" + tests, build.audit.WASM)[0] == "ok"


@pytest.mark.skipif(not build.audit.WASM.exists(), reason="Requires pinned Lua worker")
def test_greedy_schedule_matches_exhaustive_search():
    code = ledger()["changes"]["I295"]["answer"]
    tests = """
local pool={{start=0,finish=4},{start=2,finish=3},{start=0,finish=1},
            {start=1,finish=2},{start=1,finish=3},{start=3,finish=4}}
local function optimum(items, after)
  local best=0
  for _,item in ipairs(items) do
    if item.start >= after then
      best=math.max(best,1+optimum(items,item.finish))
    end
  end
  return best
end
for mask=0,63 do
  local a={}
  for i,item in ipairs(pool) do
    if mask & (1 << (i-1)) ~= 0 then a[#a+1]=item end
  end
  local expect=optimum(a,0)
  local chosen=select_intervals(a)
  assert(#chosen==expect)
  for i=2,#chosen do assert(chosen[i].start >= chosen[i-1].finish) end
end
"""
    assert build.lua.run_lua(code + "\n" + tests, build.audit.WASM)[0] == "ok"
