"""Regression tests for the joint Lua and assistant pair review."""

import json
from collections import Counter
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import apply_sft_review_v9 as build


def ledger():
    return json.loads(build.LEDGER.read_text(), object_pairs_hook=build.gen.unique_keys)


def test_group_overlaps_and_batch_coverage():
    assert build.components([("a", "b"), ("c", "d"), ("b", "c"), ("x", "y")]) == [
        ["a", "b", "c", "d"],
        ["x", "y"],
    ]
    data = ledger()
    ids = [k for group in data["groups"].values() for k in group["ids"]]
    assert len(set(ids)) == len(ids) == 166
    assert Counter(k.startswith("GA-") for k in ids) == {False: 95, True: 71}
    assert len(data["groups"]) == 60
    assert Counter(
        g["batch"]
        for g in data["groups"].values()
        for k in g["ids"]
        if k in data["changes"]
    ) == {"tests": 16, "code": 18, "assistant": 40}
    for k, patch in data["changes"].items():
        assert k in ids
        if k.startswith("GA-"):
            check = patch["private"]
            build.gen.check(patch["answer"], check["checks"])
            if k.startswith("GA-M"):
                build.gen.check(patch["first_answer"], check["first_checks"])
                with pytest.raises(build.gen.Retry):
                    build.gen.check(patch["first_answer"], check["checks"])
        else:
            build.lua.validate(
                k, {**patch, **patch["private"], "assistant": patch["answer"]}
            )


@pytest.mark.skipif(not build.QUEUE.exists(), reason="Local v8 audit required")
def test_source_pairs_and_scope():
    data = ledger()
    pairs, owners = build.assignments(data)
    assert len(pairs) == 167
    assert all(owners[a] == owners[b] for _, a, b in pairs)
    data["changes"]["I999"] = {}
    with pytest.raises(ValueError, match="outside"):
        build.assignments(data)
    del data["changes"]["I999"]
    data["groups"]["L1"]["ids"].pop()
    with pytest.raises(ValueError, match="changed members"):
        build.assignments(data)


@pytest.mark.skipif(
    not build.QUEUE.exists() or not build.audit.WASM.exists(),
    reason="Local v8 bundles and Lua worker required",
)
def test_replay_and_pair_families():
    data = ledger()
    rows, _, _ = build.prepare(data, build.audit.tokenizer())
    original = (
        row
        for ds in build.SIGNALS
        for row in build.audit.read_bundle(
            build.prior.OUT / f"{ds}_sft" / "candidates_1000", ds
        )
    )
    by_id = {}
    for old, new in zip(original, rows, strict=True):
        ds, n, r, check = new
        key = r["id"]
        if key not in data["changes"]:
            assert old == new
            continue
        by_id[key] = (r, check)
        assert old[:2] == (ds, n) and n > 100
        for field in (
            "id",
            "check_id",
            "split",
            "primary_intent",
            "output_format",
            "runtime",
        ):
            assert r.get(field) == old[2].get(field)
        assert r["provenance"]["replaces_v8"] == build.gen.digest(old[2]["messages"])
        assert r["family_id"] != old[2]["family_id"]
        assert check != old[3]
        assert len(r["messages"]) == len(old[2]["messages"])
    assert by_id.keys() == data["changes"].keys()
    for impl, test in (("I345", "T169"), ("I245", "T185")):
        implementation = by_id[impl][0]
        assertions = by_id[test][0]
        assert implementation["family_id"] == assertions["family_id"]
        code = (
            implementation["messages"][-1]["content"]
            + "\n"
            + assertions["messages"][-1]["content"]
        )
        assert build.lua.run_lua(code, build.audit.WASM)[0] == "ok"


@pytest.mark.skipif(not build.audit.WASM.exists(), reason="Lua worker required")
def test_lua_boundary_cases():
    patches = ledger()["changes"]
    program = "\n".join(
        patches[k]["answer"] for k in ("I246", "I309", "I169", "I209", "I367")
    )
    probes = """
assert(page_ranges({1,3,4,5,7,9,10})=="1,3-5,7,9-10")
for _,s in ipairs({"", "]", "]=", "]]", "]==]_", "]]=]=", "a]]b]=]c]==]d"}) do
  local literal = long_literal(s)
  local eq = literal:match("^%[(=*)%[")
  assert(eq and literal == "[" .. eq .. "[" .. s .. "]" .. eq .. "]")
  for i=0,#eq do
    local close = "]" .. string.rep("=",i) .. "]"
    local at = (s .. close):find(close,1,true)
    assert((at == #s+1) == (i == #eq))
  end
end
assert(parse_integer(tostring(math.maxinteger))==math.maxinteger)
assert(parse_integer(tostring(math.mininteger))==math.mininteger)
local first,n=longest_run({false,false,1,1,2,2})
assert(first==false and n==2)
local values,slots=compact_slots({[11]=false,[2]="A",[12345]="B"})
assert(#values==3 and values[2]==false and slots[2]==11 and slots[3]==12345)
"""
    assert build.lua.run_lua(program + "\n" + probes, build.audit.WASM)[0] == "ok"
