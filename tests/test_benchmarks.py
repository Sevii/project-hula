"""Unit tests for unified `shared.benchmarks` (`hula-bench`, `lm_eval_adapter`, `math500`, `sampling`, `compare`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from shared.benchmarks import BENCHMARK_CATALOG, resolve_depth_kwargs
from shared.benchmarks.cli import main as bench_cli_main
from shared.benchmarks.compare import (
    DEFAULT_SI1_BASELINE,
    extract_hula_row,
    extract_si1_row,
    render_comparison_markdown,
)
from shared.benchmarks.lm_eval_adapter import HulaLoglikelihoodEngine
from shared.benchmarks.math500 import (
    extract_last_boxed,
    extract_math_answer,
    grade_math500_completion,
    math_equivalent,
    summarize_math500_rows,
)
from shared.benchmarks.sampling import majority_vote, strip_think, summarize_voting


@dataclass
class _TinyCfg:
    vocab_size: int = 32
    d_model: int = 16
    max_seq_len: int = 64
    mode: str = "mantis_turbo"
    default_eval_cycles: int = 6


class _TinyCausalModel(nn.Module):
    """Minimal causal model matching Hula's `final_hidden` + `tok_emb` + `make_cache` contract."""

    ARCH = "mantis_turbo"

    def __init__(self) -> None:
        super().__init__()
        self.cfg = _TinyCfg()
        self.tok_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        # Causal depthwise conv so earlier tokens never depend on later right-padding tokens!
        self.proj = nn.Linear(self.cfg.d_model, self.cfg.d_model, bias=False)

    def make_cache(self, batch_size: int = 1, max_seq_len: int = 64, **_kwargs: Any) -> dict[str, Any]:
        return {"pos": 0, "bsz": batch_size, "max_seq_len": max_seq_len}

    def forward_hidden(self, input_ids: torch.Tensor, cache: Any = None, **_kwargs: Any):
        h = self.tok_emb(input_ids)
        # Strictly causal cumulative mean so position t depends ONLY on 0..t
        b, t, d = h.shape
        if cache is None:
            csum = torch.cumsum(h, dim=1)
            denom = torch.arange(1, t + 1, device=h.device, dtype=h.dtype).view(1, t, 1)
            out = self.proj(csum / denom)
        else:
            out = self.proj(h)
        return out, None


def _tiny_tokenizer() -> Tokenizer:
    vocab = {
        "<|pad|>": 0,
        "<|eos|>": 1,
        "hello": 2,
        "world": 3,
        "math": 4,
        "is": 5,
        "fun": 6,
        "the": 7,
        "answer": 8,
        "42": 9,
        "foo": 10,
        "bar": 11,
        "baz": 12,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|pad|>"))
    tok.pre_tokenizer = Whitespace()
    return tok


def test_strip_think_and_majority_voting():
    assert strip_think("<think>step 1\nstep 2</think>\n#### 42") == "#### 42"
    assert strip_think("<think>unclosed reasoning 12") == "unclosed reasoning 12"
    assert strip_think("plain answer 7") == "plain answer 7"

    assert majority_vote(["10", "42", "42", "10"], k=4) == "10"  # tie broken by first seen
    assert majority_vote([None, "5", "7", "7"], k=4) == "7"
    assert majority_vote([None, None], k=2) is None

    outcomes = [
        {"prediction": "3", "correct": 0},
        {"prediction": "4", "correct": 1},
        {"prediction": "4", "correct": 1},
        {"prediction": "5", "correct": 0},
        {"prediction": "4", "correct": 1},
        {"prediction": "3", "correct": 0},
        {"prediction": "4", "correct": 1},
        {"prediction": "9", "correct": 0},
    ]
    v = summarize_voting(outcomes, ks=(4, 8))
    assert v["maj_at_4"] == 1
    assert v["pass_at_4"] == 1
    assert v["maj_at_8"] == 1
    assert v["pass_at_8"] == 1
    assert v["sample_valid_rate"] == 1.0


def test_math500_extraction_and_equivalence():
    assert extract_last_boxed(r"Thus $\boxed{\frac{\sqrt{3}}{2}}$.") == r"\frac{\sqrt{3}}{2}"
    assert extract_last_boxed(r"First \boxed{1}, actually \boxed{(2, -3)}") == "(2, -3)"
    assert extract_math_answer("<think>x=1/2</think>\nTherefore \\boxed{\\dfrac{2}{4}}.") == r"\dfrac{2}{4}"
    assert extract_math_answer("#### 1,250") == "1,250"

    assert math_equivalent(r"\dfrac{2}{4}", "0.5")
    assert math_equivalent("1,250", "1250")
    assert math_equivalent(r"\left( 3, 4 \right)", "(3,4)")
    assert math_equivalent(r"45^{\circ}", "45")
    assert not math_equivalent("3", "4")

    g = grade_math500_completion(r"<think>2+2=4</think> \boxed{\frac{8}{2}}", "4")
    assert g["correct"] == 1 and g["status"] == "pass"

    summary = summarize_math500_rows(
        [
            {"level": 1, "subject": "Algebra", "correct": 1, "valid": 1, "new_tokens": 50, "maj_at_4": 1, "pass_at_4": 1, "maj_at_8": 1, "pass_at_8": 1},
            {"level": 5, "subject": "Geometry", "correct": 0, "valid": 1, "new_tokens": 80, "maj_at_4": 0, "pass_at_4": 1, "maj_at_8": 1, "pass_at_8": 1},
        ]
    )
    assert summary["pass_at_1"] == 0.5
    assert summary["maj_at_8"] == 1.0
    assert summary["by_level"]["1"]["pass_at_1"] == 1.0


def test_lm_eval_engine_batch_invariance_and_depth_dispatch():
    torch.manual_seed(0)
    model = _TinyCausalModel().eval()
    tok = _tiny_tokenizer()

    assert resolve_depth_kwargs(model, 12)["cycles"] == 12
    assert resolve_depth_kwargs(model, None)["cycles"] == 6

    pairs = [
        ("hello world", "math is fun"),
        ("the answer", "42"),
        ("foo", "bar baz"),
        ("", "hello world"),
    ]

    eng_b1 = HulaLoglikelihoodEngine(model, tok, torch.device("cpu"), batch_size=1, use_bf16=False)
    eng_b4 = HulaLoglikelihoodEngine(model, tok, torch.device("cpu"), batch_size=4, use_bf16=False)

    res_b1 = eng_b1.score_loglikelihoods(pairs)
    res_b4 = eng_b4.score_loglikelihoods(pairs)
    assert len(res_b1) == len(res_b4) == len(pairs)
    for (lp1, g1), (lp4, g4) in zip(res_b1, res_b4, strict=True):
        assert abs(lp1 - lp4) < 1e-5
        assert g1 == g4


def test_si1_baseline_and_comparison_report(tmp_path: Path):
    si1 = extract_si1_row(DEFAULT_SI1_BASELINE)
    assert si1["params_m"] == 72.9
    assert si1["metrics"]["gsm8k_pass1"] == pytest.approx(0.1895)
    assert si1["metrics"]["arc_challenge_norm"] == pytest.approx(0.2730375, rel=1e-4)

    lm_p = tmp_path / "lm.json"
    lm_p.write_text(
        json.dumps(
            {
                "parameters": 25_652_976,
                "results": {
                    "arc_challenge": {"acc": 0.24, "acc_norm": 0.28},
                    "arc_easy": {"acc": 0.49, "acc_norm": 0.44},
                    "sciq": {"acc": 0.80},
                    "piqa": {"acc": 0.59},
                    "winogrande": {"acc": 0.51},
                    "hellaswag": {"acc": 0.30, "acc_norm": 0.32},
                },
            }
        ),
        encoding="utf-8",
    )
    ml_p = tmp_path / "ml.json"
    ml_p.write_text(
        json.dumps(
            {
                "tasks": {
                    "gsm8k": {"score": 0.21, "maj_at_8": 0.26},
                    "mbpp-lua": {"score": 0.35},
                },
                "domains": {"logic": 0.52},
            }
        ),
        encoding="utf-8",
    )
    m5_p = tmp_path / "m5.json"
    m5_p.write_text(json.dumps({"pass_at_1": 0.05, "maj_at_4": 0.07, "maj_at_8": 0.08, "pass_at_8": 0.20}), encoding="utf-8")

    cand = extract_hula_row(
        name="Mantis-Turbo-1B",
        stage="base",
        pretrain_tok_b=1.0,
        lm_eval_path=lm_p,
        math_lua_path=ml_p,
        math500_path=m5_p,
    )
    assert cand["params_m"] == 25.65
    md = render_comparison_markdown(si1, [cand])
    assert "Mantis-Turbo-1B" in md
    assert "GSM8K (pass@1)" in md
    assert "+2.05 pp" in md


def test_hula_bench_cli_list(capsys):
    rc = bench_cli_main(["list", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    names = {x["name"] for x in data}
    assert {"core", "math-lua", "math500", "lm-eval", "instructions", "maze", "hf-baseline", "compare"} <= names
    assert len(data) == len(BENCHMARK_CATALOG)
