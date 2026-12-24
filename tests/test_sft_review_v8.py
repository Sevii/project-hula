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
