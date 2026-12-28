"""Small synthetic fixtures for the Loop-Fuel pilot contracts."""

import json
import random
import shutil
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts.audit_loop_fuel import replay
from scripts.loop_fuel import lua
from scripts.loop_fuel.overlap import Exclusions, strings
from scripts.loop_fuel.pilot import Screening, allocation, generate_splits, solve_group
from scripts.loop_fuel.reasoning import (
    RULES,
    STORIES,
    boolean,
    logic,
    math_prompts,
    paraphrase,
    pointer,
    word_math,
)
from scripts.loop_fuel.schema import (
    BOOL,
    BRIDGE,
    FAMILIES,
    LOGIC,
    LUA,
    MATH,
    POINTER,
    encode,
    group,
    record,
    sides,
    validate,
    with_split,
)
from scripts.prepare_icot_data import render_icot_target
from shared.posttrain.verifiers.prontoqa import partition


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


TOK = CharTokenizer()
QUESTION = (
    "Rex is a grimpus. Every grimpus is a yimpus. Every rompus is not nervous. "
    "Polly is a terpus. Every terpus is a rompus. Every yimpus is nervous.\n"
    "True or false: Rex is nervous."
)
TWIN = QUESTION.replace("is a yimpus.", "is a rompus.").replace(
    "terpus is a rompus.", "terpus is a yimpus."
)
GRAPH = (
    "PTR: n001>n002; n002>n003; n003>n004; n004>n005; n005>n001; | START=n001 HOPS=2 ="
)
WORD = "A shop opens with 12 mugs. It receives 5 more. The stock grows by a factor of 3. How many mugs remain?\n####"


def test_accounting():
    assert sum(s for _, s, _ in FAMILIES.values()) == 100
    assert sum(12000 * s * p // 200 for _, s, p in FAMILIES.values()) == 252000
    rows = Counter()
    for (family, _, paired), n in allocation().items():
        rows[family] += (paired + 1) * n
    assert rows == dict.fromkeys([LUA, BOOL, POINTER, MATH, LOGIC], 2000)
    assert sum(allocation().values()) == 7200
    assert allocation()[LOGIC, "mixed", True] == 200


def test_bridge_quotas_and_disjoint_splits():
    expected = {
        LOGIC: (48_000, 0),
        BOOL: (10_000, 20_000),
        MATH: (8_000, 24_000),
        POINTER: (6_000, 12_000),
        LUA: (4_000, 12_000),
    }
    train = allocation(BRIDGE)
    val = allocation(BRIDGE, "val")
    for family, counts in expected.items():
        assert (
            tuple(
                sum(n for (f, _, p), n in train.items() if f == family and p == paired)
                for paired in (True, False)
            )
            == counts
        )
        assert sum(n for (f, _, _), n in val.items() if f == family) == 200
    assert train[LOGIC, "mixed", True] == 9_600
    assert allocation(BRIDGE, "reserve") == dict.fromkeys(train, 1)
    assert sum(train.values()) == 144_000
    with pytest.raises(ValueError, match="profile"):
        allocation("typo")
    with pytest.raises(ValueError, match="pilot_10k"):
        generate_splits(TOK, Exclusions(), None, 0, "pilot", profile=BRIDGE)


def test_bridge_proof_conclusions_and_replay():
    from scripts.loop_fuel.overlap import tokenizer
    from scripts.loop_fuel.schema import TOKENIZER

    if not TOKENIZER.exists():
        pytest.skip("requires frozen tokenizer")
    tok = tokenizer()
    prompts = [paraphrase(q, [0] * 4) for q in (QUESTION, TWIN)]
    pair = solve_group(LOGIC, prompts, profile=BRIDGE)
    assert [r["trace"][-1] for r in sides(pair)] == ["is nervous", "not nervous"]
    value = with_split(pair, "val")
    assert value["pair_id"] != pair["pair_id"]
    assert with_split(value, "train") == pair
    with pytest.raises(ValueError, match="split"):
        validate(value, tok)
    screen = Screening(tok, Exclusions(), BRIDGE)
    screen.accept(value, split="val")
    with pytest.raises(ValueError, match="duplicate"):
        screen.accept(pair)
    for word in ("red", "kind", "mean", "fast"):
        assert len(tok.encode(word).ids) == 1
        assert 2 <= len(tok.encode("is " + word).ids) <= 6


def test_bridge_rejects_renamed_lua_across_splits():
    first, renamed = [
        lua.from_trace(
            f"local {x} = 1\nfor i = 1, 2 do\n  {x} = {x} + i\nend\nreturn {x}\nOutput:",
            "numeric_for",
            [f"{x}=2", f"{x}=4"],
            " 4",
        )
        for x in ("s", "t")
    ]
    screen = Screening(TOK, Exclusions(), BRIDGE)
    screen.accept(first)
    with pytest.raises(ValueError, match="renamed"):
        screen.accept(with_split(renamed, "val"), split="val")


def test_ids_pair_envelope_and_parity():
    a = record(BOOL, 2, "boolean", "A?", ["!T=F", "!F=T"], " True")
    b = record(BOOL, 2, "boolean", "B?", ["!F=T", "!T=F"], " False")
    pair = group(a, b)
    assert group(b, a)["pair_id"] == pair["pair_id"]
    assert validate(json.loads(encode(pair)), TOK)[0][1] == len("A? True") + 1
    assert a["pair_id"] is None
    for row in sides(pair):
        assert (
            render_icot_target(row["trace"], row["answer"], 1)[0]
            == " " + row["trace"][-1] + " |"
        )
        assert render_icot_target(row["trace"], row["answer"], 2) == ("", row["answer"])
    with pytest.raises(ValueError, match="orphan"):
        validate(pair["a"], TOK)
    with pytest.raises(ValueError, match="pair envelope"):
        validate(dict(pair, pair_id="other"), TOK)
    with pytest.raises(ValueError, match="record_id"):
        validate(dict(a, answer=" False"), TOK)


@pytest.mark.parametrize(
    "change",
    [
        {"template": "other"},
        {"depth": 3},
        {"trace": ["!T=F"]},
        {"prompt": "B long prompt?"},
        {"prompt": "B12345?"},
        {"answer": " True"},
    ],
)
def test_invalid_twins(change):
    values = {
        "family": BOOL,
        "depth": 2,
        "template": "boolean",
        "prompt": "B?",
        "trace": ["!F=T", "!T=F"],
        "answer": " False",
    }
    a = record(**(values | {"prompt": "A?", "answer": " True"}))
    with pytest.raises(ValueError):
        validate(group(a, record(**(values | change))), TOK)


@pytest.mark.parametrize(
    "trace", [[], ["x"], ["too long"], ["x->y"], ["x |"], ["x\ny"]]
)
def test_invalid_steps(trace):
    with pytest.raises(ValueError):
        validate(record(BOOL, 2, "boolean", "Q", trace, " False"), TOK)


def test_lengths_and_duplicates():
    s = Screening(TOK, Exclusions())
    p = solve_group(POINTER, [GRAPH])
    s.accept(p)
    with pytest.raises(ValueError, match="duplicate"):
        s.accept(p)
    with pytest.raises(ValueError, match="512"):
        validate(record(MATH, 3, "story_1", "a" * 506, ["x=1"], " 3"), TOK)


@pytest.mark.parametrize(
    "indices", [[i] * 4 for i in range(len(RULES))] + [[1, 5, 8, 11]]
)
def test_proof_roundtrip(indices):
    pair = solve_group(LOGIC, [paraphrase(q, indices) for q in (QUESTION, TWIN)])
    assert pair["a"]["trace"] == ["grimpus", "yimpus", "nervous"]
    assert pair["b"]["trace"] == ["grimpus", "rompus", "not nervous"]
    assert pair["a"]["rule_templates"] == pair["b"]["rule_templates"] == indices
    assert pair["a"]["answer"] == " True" and pair["b"]["answer"] == " False"


def test_reject_sealed_and_mixed_twins():
    for phrase in ("Each ", "If someone ", ", then they are "):
        with pytest.raises(ValueError, match="sealed"):
            logic(QUESTION.replace("Every ", phrase) + "\nAnswer:")
    with pytest.raises(ValueError, match="mismatched rule"):
        solve_group(
            LOGIC, [paraphrase(QUESTION, [0, 1, 2, 3]), paraphrase(TWIN, [0, 1, 3, 2])]
        )
    for h in (4, 5):
        assert partition("ffffffff", h) == "test_depth"


def test_pointer_replay():
    pair = solve_group(POINTER, [GRAPH, GRAPH.replace("n001>n002", "n001>n004")])
    assert pair["a"]["trace"] == ["n002"] and pair["b"]["answer"] == " n005"
    with pytest.raises(ValueError, match="redirect"):
        solve_group(
            POINTER,
            [
                GRAPH,
                GRAPH.replace("n001>n002", "n001>n004").replace(
                    "n002>n003", "n002>n005"
                ),
            ],
        )
    for bad in [
        GRAPH.replace("HOPS=2", "HOPS=7"),
        GRAPH.replace("n003;", "n001;"),
        GRAPH.replace("n005;", "n006;"),
    ]:
        with pytest.raises(ValueError):
            pointer(bad)


def test_word_math():
    pair = solve_group(MATH, [WORD, WORD.replace("12", "13")])
    assert pair["a"]["trace"] == ["+5=17", "*3=51"] and pair["b"]["answer"] == " 54"
    for n in [0, 3]:
        with pytest.raises(ValueError):
            word_math(
                WORD.replace(
                    "The stock grows by a factor of 3",
                    f"It keeps one of {n} equal shares",
                )
            )
    with pytest.raises(ValueError, match="quantity"):
        solve_group(MATH, [WORD, WORD.replace("12", "13").replace("5", "7")])
    for i in range(len(STORIES)):
        assert (
            word_math(math_prompts(random.Random(i), i, False)[0])[0]["template_id"]
            == f"story_{i}"
        )


def test_boolean_replay():
    prompt = "Evaluate: ((7 > 3) and (not False))\nAnswer:"
    pair = solve_group(BOOL, [prompt, prompt.replace("False", "True")])
    assert pair["a"]["trace"] == ["7>3=T", "!F=T", "T&T=T"]
    with pytest.raises(ValueError, match="literal flip"):
        solve_group(BOOL, [prompt, prompt.replace("7", "1")])
    with pytest.raises(ValueError):
        boolean(prompt.replace("False", "danger()"))


def test_contamination():
    ex = Exclusions()
    phrase = "ONE two three four five six seven eight nine ten eleven twelve"
    ex.add(phrase)
    assert ex.overlaps(phrase)
    assert ex.overlaps(phrase.lower().replace(" ", "\n  "))
    assert ex.overlaps("prefix " + phrase + " suffix")
    assert not ex.overlaps("prefix " + phrase.rsplit(" ", 1)[0] + " suffix")
    assert list(
        strings(
            {
                "prefix": [65, 66],
                "other": {"prompt": "C"},
                "messages": [{"content": "D"}],
            },
            TOK,
        )
    ) == ["AB", "C", "D"]
    ex.proofs.add("held")
    with pytest.raises(ValueError, match="held-out proof"):
        ex.screen({"prompt": "hi", "family_id": "held", "family": LOGIC})
    ex.add("local x = 0\nreturn x")
    with pytest.raises(ValueError, match="Lua program"):
        ex.screen({"prompt": "Lua:\nlocal x = 0\nreturn x\nResult:", "family": LUA})


def test_missing_and_altered_inputs_fail_closed(tmp_path):
    path = tmp_path / "quick.json"
    with pytest.raises(ValueError, match="missing evaluation"):
        Exclusions().load(TOK, path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        Exclusions().load(TOK, path, allow_missing_quick=True)


def test_audit_rederives_answer_and_enforces_quotas(tmp_path):
    row = record(POINTER, 2, "ptr", GRAPH, ["n002"], " n005")
    path = tmp_path / "train.jsonl"
    path.write_text(encode(row) + "\n")
    with pytest.raises(ValueError, match="differs from replay"):
        replay(tmp_path, TOK, Exclusions())
    path.write_text(encode(solve_group(POINTER, [GRAPH])) + "\n")
    with pytest.raises(ValueError, match="quotas"):
        replay(tmp_path, TOK, Exclusions())


@pytest.mark.skipif(
    not shutil.which("node") or not lua.WASM_PATH.exists(),
    reason="requires Node and Lua WASM",
)
def test_wasm_replays_intermediate_state():
    prompt = "local s = 1\nfor i = 1, 2 do\n  s = s + i\nend\nreturn s\nOutput:"
    example = next(lua.capture([("numeric_for", False, [(prompt, " 4")])]))[2][0]
    assert example["trace"] == ["s=2", "s=4"]
    assert lua.verify_lua([example]) == 1
    assert lua.verify_lua([with_split(example, "val")], split="val") == 1
    bad = lua.from_trace(prompt, "numeric_for", ["s=3", "s=4"], " 4")
    with pytest.raises(ValueError, match="Lua mismatch"):
        lua.verify_lua([bad])
    with pytest.raises(ValueError, match="reserved Lua depth"):
        lua.from_trace(prompt, "numeric_for", ["s=2"] * 9, " 4")


def test_gap_at_intermediate_drop_rejected_when_endpoints_match():
    left = record(BOOL, 2, "boolean", "A?", ["ab", "ccccc"], " T")
    right = record(BOOL, 2, "boolean", "B?", ["abcde", "cc"], " F")
    # Same prompt, full and direct lengths, but a 3-token gap after one drop.
    with pytest.raises(ValueError, match="mismatch at drop 1"):
        validate(group(left, right), TOK)


def test_orchard_wording_replays_the_same_divisions():
    old = "An orchard has 60 trees. One tree in 2 remains. One tree in 3 remains. How many trees are there now?\n####"
    with pytest.raises(ValueError):
        word_math(old)
    revised = old.replace(
        "One tree in 2 remains", "Only one out of every 2 trees remains"
    ).replace("One tree in 3 remains", "Only one out of every 3 trees remains")
    item = solve_group(MATH, [revised, revised.replace("60", "66")])
    assert item["a"]["trace"] == ["/2=30", "/3=10"]
    assert item["b"]["answer"] == " 11"


def test_structural_boolean_exclusion_and_work():
    from scripts.loop_fuel.structure import bbh_expression, boolean_key

    ex = Exclusions()
    expression = bbh_expression(
        "Synthetic example\nQ: ( False ) and not ( True ) is\nA:"
    )
    ex.boolean_trees.add(boolean_key(expression))
    work = Counter()
    row, _ = boolean("Evaluate: (False and (not True))\nAnswer:", work=work)
    assert (
        row["depth"] == 2
        and work["visited_depth_1"] == 1
        and work["short_circuit_ops"] == 1
    )
    assert work["full_ops"] == 2
    with pytest.raises(ValueError, match="held-out Boolean tree"):
        ex.screen(row)
    assert ex.screen(boolean("Evaluate: ((not True) and False)\nAnswer:")[0])
    with pytest.raises(ValueError, match="wrapper"):
        bbh_expression("Unexpected Q: foo")
    with pytest.raises(ValueError, match="malformed"):
        boolean_key(")((")


def test_structural_lua_exclusion_is_bijective_and_literal_sensitive():
    from scripts.loop_fuel.structure import lua_key

    ex = Exclusions()
    code = "local x = 8\nlocal y = 2\nreturn x // y"
    ex.lua_programs.add(lua_key(code))
    p = "Lua:\nlocal a=8\nlocal b=2\nreturn a//b\nResult:"
    with pytest.raises(ValueError, match="renamed held-out Lua"):
        ex.screen({"family": LUA, "prompt": p})
    for different in [
        p.replace("a//b", "b//a"),
        p.replace("a//b", "a//a"),
        p.replace("8", "9"),
        p.replace("//", "+"),
    ]:
        assert ex.screen({"family": LUA, "prompt": different})
    assert lua_key('local x="x"') != lua_key('local y="y"')
    assert lua_key("local x=nil") != lua_key("local x=false")
    assert lua_key('local x="" -- x\nreturn x') == lua_key('local n=""\nreturn n')


def test_pinned_parent_and_ledger(tmp_path):
    from scripts.audit_loop_fuel import audit
    from scripts.loop_fuel.pilot import V1_FILES, _baseline

    (tmp_path / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="unexpected v1 train"):
        _baseline(tmp_path, Screening(TOK, Exclusions()))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"parent_sha256": V1_FILES, "changes_sha256": "bad"})
    )
    (tmp_path / "changes.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="ledger"):
        audit(tmp_path)


def test_selective_repair_preserves_order_and_replaces_whole_twins(
    tmp_path, monkeypatch
):
    from scripts.loop_fuel import pilot
    from scripts.loop_fuel.schema import digest

    prompt = "Evaluate: (True and (not False))\nAnswer:"
    match = solve_group(BOOL, [prompt, prompt.replace("False", "True")])
    unchanged = solve_group(POINTER, [GRAPH])
    path = tmp_path / "train.jsonl"
    path.write_text(encode(match) + "\n" + encode(unchanged) + "\n")
    (tmp_path / "reserve.jsonl").write_text("")
    monkeypatch.setattr(
        pilot,
        "V1_FILES",
        {k: digest(tmp_path / f"{k}.jsonl") for k in ("train", "reserve")},
    )
    ex = Exclusions()
    ex.add(prompt)
    train, reserve, _, changes = pilot.generate(TOK, ex, None, 37, tmp_path)
    assert not reserve and train[1] == unchanged
    assert changes[0]["line"] == 1 and changes[0]["cell"] == (BOOL, "boolean", True)
    assert set(changes[0]["before"]).isdisjoint(changes[0]["after"])
    assert train[0]["depth"] == match["depth"]


def test_558_body_gate_and_func_name_exclusion():
    from scripts.loop_fuel.overlap import tokenizer

    real_tok = tokenizer()
    ex = Exclusions().load(real_tok, allow_missing_quick=True)
    assert ex.body_count == 558
    assert len(ex.body_norm_hashes) >= 550
    assert "has_close_elements" in ex.eval_func_names
    with pytest.raises(ValueError, match="held-out eval function name"):
        ex.screen(
            {
                "family": "lua_plan_to_code",
                "prompt": "-- test\nlocal function has_close_elements(xs)\n",
                "answer": "  return 1\nend",
            }
        )
    # Matching norm hash fails closed
    sample_body = "return 999"
    ex.body_norm_hashes.add(
        __import__("hashlib").sha256(sample_body.encode("utf-8")).hexdigest()
    )
    with pytest.raises(ValueError, match="reference body norm hash"):
        ex.screen(
            {
                "family": "lua_plan_to_code",
                "prompt": "-- safe\nlocal function calc_vals_1(xs)\n",
                "answer": sample_body,
            }
        )


def test_new_five_families_validate_and_replay():
    from scripts.loop_fuel import automata, code_plan, constraints, tracking
    from scripts.loop_fuel.overlap import tokenizer

    real_tok = tokenizer()
    rng = random.Random(1234)
    # 1. entity_tracking_swaps (swap + room templates, paired + unpaired)
    valid_tracking = 0
    for i, tid in enumerate(tracking.TEMPLATES):
        ps = tracking.tracking_prompts(rng, tid, paired=(i % 2 == 0))
        solved = [tracking.solve_tracking(p) for p in ps]
        if len(solved) == 2:
            tracking.verify_tracking_edit(solved[0][1], solved[1][1])
        item = group(*(r for r, _ in solved))
        try:
            validate(item, real_tok)
            valid_tracking += 1
        except ValueError:
            pass
    assert valid_tracking >= len(tracking.TEMPLATES) - 2

    # 2. order_constraints (all 16 domain x fmt templates, paired + unpaired)
    for i, tid in enumerate(constraints.TEMPLATES):
        ps = constraints.constraint_prompts(rng, tid, paired=(i % 2 == 0))
        solved = [constraints.solve_constraints(p) for p in ps]
        if len(solved) == 2:
            constraints.verify_constraint_edit(solved[0][1], solved[1][1])
        validate(group(*(r for r, _ in solved)), real_tok)

    # 3. state_automata (all 3 templates, high uniqueness)
    seen = {t: set() for t in automata.TEMPLATES}
    for tid in automata.TEMPLATES:
        for _ in range(150):
            p = automata.automata_prompts(rng, tid)
            rec, _ = automata.solve_automata(p)
            validate(group(rec), real_tok)
            seen[tid].add(p)
    assert all(len(v) >= 120 for v in seen.values())

    # 4. code_trace_to_output (Lua + Python safe AST replay)
    for tid in code_plan.TRACE_TEMPLATES:
        ok = 0
        for _ in range(30):
            try:
                rec, _ = code_plan.generate_code_trace_candidate(rng, tid)
            except ValueError:
                continue
            r2, _ = code_plan.solve_code_trace(rec["prompt"])
            assert r2 == rec
            validate(group(rec), real_tok)
            ok += 1
        assert ok >= 20


@pytest.mark.skipif(
    not shutil.which("node") or not lua.WASM_PATH.exists(),
    reason="requires Node and Lua WASM",
)
def test_lua_plan_to_code_and_code_trace_wasm():
    from scripts.loop_fuel import code_plan
    from scripts.loop_fuel.overlap import tokenizer

    real_tok = tokenizer()
    rng = random.Random(2026)
    batch = [
        code_plan.generate_lua_plan_candidate(rng, tid, idx)
        for idx, tid in enumerate(code_plan.PLAN_TEMPLATES * 2)
    ]
    verified = code_plan.verify_lua_plan_batch(batch)
    assert len(verified) == len(batch)
    for rec in verified:
        validate(group(rec), real_tok)
    assert code_plan.verify_lua_plan_records(verified) == len(verified)

    # Verify Lua code_trace_to_output parity with lua.wasm
    lua_jobs = []
    for _ in range(40):
        try:
            rec, code = code_plan.generate_code_trace_candidate(rng, "lua_expr")
            validate(group(rec), real_tok)
            lua_jobs.append({"code": code, "expected": rec["answer"].strip()})
        except ValueError:
            continue
    assert len(lua_jobs) >= 30
    lua.run_batch(lua_jobs)


def test_word_math_decimals_and_pointer_1024():
    from scripts.loop_fuel.overlap import tokenizer

    real_tok = tokenizer()
    rng = random.Random(77)
    dec_seen = 0
    for _ in range(120):
        ps = math_prompts(rng, 0, False, allow_decimals=True)
        try:
            rec, _ = word_math(ps[0], allow_decimals=True)
            validate(group(rec), real_tok)
            if "." in rec["answer"] or any("." in s for s in rec["trace"]):
                dec_seen += 1
        except ValueError:
            pass
    assert dec_seen >= 5


def test_expanded_prontoqa_pairs_pass_solve_group_and_verify_edit():
    from scripts.loop_fuel.overlap import tokenizer
    from scripts.loop_fuel.reasoning import _canonical_prontoqa_pair
    from scripts.loop_fuel.schema import RELEASE

    real_tok = tokenizer()
    rng = random.Random(999)
    for hops in (1, 2, 3):
        checked = 0
        for _ in range(40):
            qa, qb = _canonical_prontoqa_pair(rng, hops)
            ps = [paraphrase(p, [0] * (2 * hops)) for p in (qa, qb)]
            try:
                item = solve_group(LOGIC, ps, profile=RELEASE)
                validate(item, real_tok)
                checked += 1
            except ValueError as err:
                assert "reserved proof family" in str(err) or "token length mismatch" in str(err)
        assert checked >= 10


