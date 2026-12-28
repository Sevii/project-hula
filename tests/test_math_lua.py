"""Math/Lua protocol tests plus optional integration checks on the private local freeze."""

import json
import shutil
from collections import Counter
from dataclasses import asdict
from decimal import Decimal
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from models.gecko50 import Gecko50ModelConfig, Gecko50Transformer
from shared.evaluation.manifest import digest
from shared.evaluation.math_lua import generate, grading, report, runner, suite
from shared.evaluation.math_lua.lua import (
    ROOT,
    WASM,
    Sandbox,
    container_command,
    lua_checks,
)
from shared.evaluation.scoring import stop_at

DATA = ROOT / suite.DEFAULT
TOKENIZER = ROOT / "data/lua_sft/tokenizer.json"
frozen = pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="local math_lua_v1 freeze absent")
wasm = pytest.mark.skipif(
    not WASM.exists() or not shutil.which("node"), reason="requires Node and pinned Lua WASM"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("cost = 32\n#### $1,030.00", "1030"),
        ("The answer is -2.", "-2"),
        ("So the answer is $-2.50.", "-2.50"),
        ("  +12\n", "12"),
        ("3 + 5 = 8", None),
        ("1,00", None),
        ("3 or 4", None),
        ("1.2.3", None),
        ("#### 2\nThe answer is 4", None),
        ("", None),
        ("#### 0.125", "0.125"),
    ],
)
def test_final_answer(text, expected):
    assert grading.number(text) == (Decimal(expected) if expected else None)


def test_flexible_diagnostic_and_caps():
    p = {"task": "gsm8k"}
    k = {"answer": "5"}
    g = {"completion": "3 + 2 = 5", "stop": "eos"}
    out = grading.grade(p, k, g)
    assert out["last_number_hit"] == 1 and out["correct"] == 0
    assert grading.grade(p, k, dict(g, completion="5", stop="limit"))["correct"] == 0
    assert stop_at("test", " body\nend\n-- done\nlocal f", suite.LUA_STOPS) == (" body\nend", "\n--")
    assert stop_at("test", "  local foo\n  end", suite.LUA_STOPS) is None
    assert stop_at("test", "A\nB", ["\n"]) == ("A", "\n")


def test_exact_labels_and_ranking_are_independent():
    boolean, choice, _ = suite.BBH
    assert grading.label(boolean, "true.") == "True"
    assert grading.label(boolean, "True or False") is None
    for invalid in ["(A", "D", "(A) because", "AB", "A or B", "A)", ""]:
        assert grading.label(choice, invalid) is None
    assert grading.label(choice, " b. ") == "(B)"
    assert grading.label(choice, "Therefore the answer is (A).", True) == "(A)"
    assert grading.label(choice, "A", True) is None
    g = {"completion": "A and B", "stop": "\n", "choice_logp": {"(A)": -2, "(B)": -1, "(C)": -4}}
    out = grading.grade({"task": choice}, {"answer": "(B)"}, g)
    assert (out["correct"], out["constant"], out["rank_hit"]) == (0, 1, 1)


def test_no_sandbox_and_domain_weighting():
    result = grading.grade({"task": "mbpp-lua"}, {}, {"completion": "return 7\nend", "stop": "eos"})
    assert result["correct"] is None and result["status"] == "unavailable"
    scores = dict.fromkeys(suite.BBH, 1)
    scores.update(gsm8k=0, swap1=1)
    assert report.domains(scores) == {"math": 0, "logic": 1}
    scores["mbpp-lua"] = 0
    assert report.domains(scores)["overall"] == pytest.approx(1 / 3)
    cmd = container_command("sha256:test")
    assert {"--read-only", "--network=none", "--pull=never", "--cap-drop=ALL", "--user=65534:65534"} <= set(
        cmd
    )


def test_grouped_pair_intervals():
    def result(*values):
        return {"gsm8k": [{"group": str(i // 2), "correct": v} for i, v in enumerate(values)]}

    a = report.paired(result(1, 0, 1, 1), result(0, 1, 0, 1))
    assert a["tasks"]["gsm8k"]["delta_pp"] == 25
    assert a["domains"]["math"]["ci95_pp"] == [0, 50]
    assert a["tasks"]["gsm8k"]["wins"] == 2
    assert report.paired(result(None), result(1))["domains"] == {}


def test_budget_and_pass_settings():
    vocab = {s: i for i, s in enumerate(["<|eos|>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.decoder = decoders.ByteLevel()
    tok.enable_truncation(max_length=1)
    p = [{"prompt": "abc", "cap": 16, "id": "p"}]
    assert len(generate.prepare_inputs(p, tok, 19)[0]) == 3
    with pytest.raises(ValueError, match="exceeds context"):
        generate.prepare_inputs(p, tok, 18)
    with pytest.raises(ValueError, match="Gecko"):
        generate.inference_settings(SimpleNamespace(ARCH="shrew16"), 1)


def test_split_ids_without_private_data():
    rows = [{"task": t, "id": f"{t}-{i}", "group": str(i // 2)} for t in suite.CORE for i in range(106)]
    splits = suite.split_ids(rows)
    assert suite.split_ids(rows[::-1]) == splits
    assert len(splits["pilot"]) == 500 and len(splits["smoke"]) == 25

    def groups(split):
        return {r["group"] for r in rows if r["task"] == "mbpp-lua" and r["id"] in splits[split]}

    assert groups("pilot").isdisjoint(groups("confirm"))


def test_choice_orders_distinguish_position_from_content():
    item = dict(
        id="toy", task=suite.BBH[1], group="scenario",
        prompt="Q: Which?\nOptions:\n(A) red\n(B) blue\n(C) green\nA:",
    )
    variants = list(suite.choice_variants(item, "choice-orders", 42))
    assert list(suite.choice_variants(item, "choice-shuffle", 42)) == variants[:1]
    assert {p["option_order"] for p in variants} == set(suite.ORDERS)
    assert len({p["id"] for p in variants}) == 6
    rows = []
    for p in variants:
        assert p["group"] == "scenario" and p["source_id"] == "toy"
        answer = next(line[:3] for line in p["prompt"].splitlines() if line.endswith(" green"))
        # Greedy decoding always emits B, while ranking follows the green option.
        scores = {label: float(label == answer) for label in suite.CHOICE_LABELS}
        gen = dict(completion="B", stop="eos", choice_logp=scores)
        rows.append(grading.grade(p, {"answer": answer}, gen))
    stats = report.choice_summary(rows)
    assert stats["hits"] == stats["constant_b_hits"] == 2
    assert stats["same_letter_all"] == 1
    assert stats["same_option_all"] == stats["correct_all"] == 0
    assert stats["rank_hits"] == 6 and stats["ranked_same_letter_all"] == 0
    assert stats["ranked_same_option_all"] == stats["ranked_correct_all"] == 1
    rows[0].update(valid=0, prediction=None, correct=0)
    assert report.choice_summary(rows)["same_letter_all"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        report.choice_summary(rows[:-1])
    with pytest.raises(ValueError, match="Malformed"):
        list(suite.choice_variants(dict(item, prompt="no options"), "choice-orders", 42))


@frozen
def test_choice_split_remaps_every_pilot_key():
    manifest, pilot = suite.load_prompts(DATA, "pilot")
    originals = {p["id"]: p for p in pilot if p["task"] in suite.BBH[1:]}
    _, variants = suite.load_prompts(DATA, "choice-orders", seed=7)
    _, shuffled = suite.load_prompts(DATA, "choice-shuffle", seed=7)
    assert len(variants) == 1200 and len(shuffled) == 200
    assert shuffled == variants[::6]
    assert shuffled != suite.load_prompts(DATA, "choice-shuffle", seed=8)[1]
    assert {p["source_id"] for p in shuffled} == originals.keys()
    keys = suite.load_keys(DATA, manifest, variants)

    def correct_text(prompt):
        label = keys[prompt["id"]]["answer"]
        return next(s[4:] for s in prompt["prompt"].splitlines() if s.startswith(label + " "))

    for p in variants:
        source = originals[p["source_id"]]
        assert "answer" not in p and p["group"] == source["group"]
        assert correct_text(p) == correct_text(source)
        if p["option_order"] == "ABC":
            assert p["prompt"] == source["prompt"]
    assert Counter(keys[p["id"]]["answer"] for p in variants) == dict.fromkeys(suite.CHOICE_LABELS, 400)


@frozen
def test_frozen_suite_contract(tmp_path):
    manifest, prompts = suite.load_prompts(DATA, "pilot")
    keys = suite.load_keys(DATA, manifest)
    assert len(keys) == 2723
    assert len(prompts) == 596
    assert len(manifest["splits"]["full"]) == 2466
    assert not set(manifest["splits"]["pilot"]) & set(manifest["splits"]["confirm"])
    assert sum(k["assertions"] for i, k in keys.items() if i.startswith("mbpp_")) == 1233
    for task in ("swap1", "swap3"):
        answers = Counter(keys[p["id"]]["answer"] for p in prompts if p["task"] == task)
        assert sorted(answers.values()) == [4] * 4
    assert all("answer" not in p and "tests" not in p for p in prompts)
    _, three = suite.load_prompts(DATA, "bbh3")
    assert len(three) == 300 and three[0]["prompt"].count("Let's think step by step.") == 4
    shutil.copytree(DATA, tmp_path / "copy")
    (tmp_path / "copy" / "keys.jsonl").write_text("")
    assert suite.load_prompts(tmp_path / "copy", "pilot")[1] == prompts
    with pytest.raises(ValueError, match="Changed grading keys"):
        suite.load_keys(tmp_path / "copy", manifest)


@frozen
@wasm
def test_wasm_luaunit_controls_and_upstream_fixture():
    sandbox = Sandbox(DATA / "luaunit.lua", backend="wasm")
    assert sandbox.info["available"] and sandbox.probe(extended=True)
    key = {"entry": "copy", "tests": lua_checks("copy", [("{1,2}", "{1,2}")]), "assertions": 1}
    assert sandbox.evaluate("local function copy(x) return x end", key) == ("pass", 1)
    assert sandbox.evaluate("local function copy(x) return {1,3} end", key) == ("assertion", 0)
    assert (
        sandbox.evaluate("local function copy(x) return x end", dict(key, assertions=2))[0] == "unavailable"
    )
    assert not sandbox.info["available"]
    fixture = (
        ROOT.parent
        / "llms/mathandlua/MultiPL-E/evaluation/test_inputs/lua-davinci-0.2-keep-HumanEval53.json"
    )
    if fixture.exists():
        row = json.loads(fixture.read_text())
        key = {"entry": "add", "assertions": 5, "tests": row["tests"]}
        engine = Sandbox(DATA / "luaunit.lua", backend="wasm")
        assert [engine.evaluate(row["prompt"] + c, key) for c in row["completions"]] == [
            ("pass", 5),
            ("syntax", 0),
        ]


@frozen
@wasm
@pytest.mark.skipif(not TOKENIZER.exists(), reason="local Loop30 tokenizer absent")
def test_native_smoke_regrade_and_compare(tmp_path):
    torch.manual_seed(1729)
    cfg = Gecko50ModelConfig(
        vocab_size=8192,
        max_seq_len=1024,
        d_model=16,
        d_ff=32,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=8,
        n_core_blocks=1,
    )
    ckpt = tmp_path / "tiny.pt"
    model = Gecko50Transformer(cfg).eval()
    torch.save(
        {
            "arch": "gecko50",
            "model_config": asdict(cfg),
            "model_state_dict": model.state_dict(),
            "tokenizer_sha256": digest(TOKENIZER),
        },
        ckpt,
    )
    args = SimpleNamespace(
        bundle=DATA,
        ckpt=ckpt,
        device="cpu",
        tokenizer=TOKENIZER,
        tokenizer_sha256=None,
        output=None,
        split="smoke",
        chat=False,
        passes=1,
        lua="wasm",
        image=None,
        wasm=WASM,
    )
    a = generate.run(args)
    b = generate.run(args)
    assert report.compare(a, b, "repeat") == {"repeat_verified": 25, "unavailable": 0}
    assert report.compare(a, b, "checkpoint")["domains"]["overall"]["delta_pp"] == 0
    args.run = a
    replay = runner.regrade(args)
    assert report.load_result(a)[0]["domains"] == report.load_result(replay)[0]["domains"]
    with pytest.raises(ValueError, match="independent"):
        report.compare(a, replay, "repeat")
    args.lua = "none"
    disabled = runner.regrade(args)
    assert set(report.load_result(disabled)[0]["domains"]) == {"math", "logic"}
    with pytest.raises(ValueError, match="graders"):
        report.compare(a, disabled, "checkpoint")
    args.lua = "wasm"
    args.passes = 2
    c = generate.run(args)
    assert "overall" in report.compare(c, a, "depth")["domains"]
    with pytest.raises(ValueError, match="inference"):
        report.compare(c, a, "checkpoint")
    (a / "items.jsonl").write_text("")
    with pytest.raises(ValueError, match="Changed items"):
        report.load_result(a)


@frozen
def test_merge_excludes_diagnostics_and_rejects_mixed_runs(tmp_path):
    # No inference or tuning on confirmation items. Exercise the saved-output join with empty strings.
    args = SimpleNamespace(bundle=DATA, output=tmp_path, lua="none", image=None, wasm=tmp_path / "missing")
    for split in ("pilot", "confirm"):
        manifest, prompts = suite.load_prompts(DATA, split)
        gens = [
            {
                "id": p["id"],
                "prompt_tokens": 1,
                "new_tokens": 1,
                "token_ids": [1],
                "stop": "eos",
                "prefill_s": 0,
                "decode_s": 0,
                "completion": "",
                "raw": "",
                "choice_logp": {label: -1.0 for label in grading.choices(p["task"])},
            }
            for p in prompts
        ]
        meta = dict(
            step=0,
            split=split,
            arch="fixture",
            model_mode="fixture",
            version=suite.VERSION,
            generation_id=split,
            peak_vram_bytes=None,
            generation_s=0,
            inference_elapsed_s=0,
            environment={},
            inference={},
            chat=False,
            context_length=2048,
            code_hash="a",
            checkpoint_hash="a",
            tokenizer="a",
            manifest_hash=digest(DATA / "manifest.json"),
            **runner.describe(prompts),
        )
        folder = runner.output_dir(tmp_path, meta)
        runner.save_generations(folder, meta, gens)
        runner.grade_run(args, meta, folder, prompts, suite.load_keys(DATA, manifest), gens)
        setattr(args, split, folder)
    out = runner.merge(args)
    summary, rows, _ = report.load_result(out)
    assert len(rows) == summary["n_core"] == 2466
    assert summary["n_diagnostics"] == 0
    assert summary["constant_logic"] == pytest.approx(0.412)
    assert "overall" not in summary["domains"]
    with pytest.raises(ValueError, match="checkpoint_hash"):
        report.compatible(summary, dict(summary, checkpoint_hash="b"), "merge")
    assert summary["tasks"]["gsm8k"]["upper_95_if_independent"] < 0.003
