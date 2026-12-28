"""Unified Markdown + JSON comparison scoreboard: Hula checkpoints vs. Superintelligence-1 v1.1.0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SI1_BASELINE = ROOT / "data" / "eval" / "baselines" / "superintelligence_1_v1.1.0.json"


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    if path.is_dir():
        p = path / "summary.json"
        if not p.is_file() and (path / "latest_summary.json").is_file():
            p = path / "latest_summary.json"
    else:
        p = path
    if not p.is_file():
        raise FileNotFoundError(f"Summary JSON not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%"


def _fmt_delta(cand: float | None, base: float | None) -> str:
    if cand is None or base is None:
        return "—"
    d = (cand - base) * 100.0
    return f"{d:+.2f} pp"


def extract_si1_row(
    si1_path: Path = DEFAULT_SI1_BASELINE,
    *,
    hf_math_lua_path: Path | None = None,
    hf_prontoqa_path: Path | None = None,
) -> dict[str, Any]:
    raw = _load_json(si1_path)
    assert raw is not None
    r = raw.get("reasoning", {})
    lm = raw.get("lm_eval_harness", {}).get("results", {})
    row: dict[str, Any] = {
        "name": f"Superintelligence-1 ({raw.get('version', 'v1.1.0')})",
        "params_m": round(raw.get("parameters", 72_900_000) / 1e6, 2),
        "pretrain_tok_b": round(raw.get("pretrain_tokens", 20_000_000_000) / 1e9, 2),
        "stage": "SFT + 2x RL",
        "metrics": {
            "gsm8k_pass1": r.get("gsm8k", {}).get("pass_at_1"),
            "gsm8k_maj8": r.get("gsm8k", {}).get("maj_at_8"),
            "math500_pass1": r.get("math_500", {}).get("pass_at_1"),
            "math500_maj4": r.get("math_500", {}).get("maj_at_4"),
            "math500_maj8": r.get("math_500", {}).get("maj_at_8"),
            "math500_pass8": r.get("math_500", {}).get("pass_at_8"),
            "arc_challenge_norm": lm.get("arc_challenge", {}).get("acc_norm"),
            "arc_challenge_acc": lm.get("arc_challenge", {}).get("acc"),
            "arc_easy_acc": lm.get("arc_easy", {}).get("acc"),
            "arc_easy_norm": lm.get("arc_easy", {}).get("acc_norm"),
            "sciq_acc": lm.get("sciq", {}).get("acc"),
            "piqa_acc": lm.get("piqa", {}).get("acc"),
            "winogrande_acc": lm.get("winogrande", {}).get("acc"),
            "hellaswag_norm": lm.get("hellaswag", {}).get("acc_norm"),
            "hellaswag_acc": lm.get("hellaswag", {}).get("acc"),
            "mbpp_lua_pass1": None,
            "humaneval_lua_pass1": None,
            "bbh_avg": None,
            "prontoqa_45_paired": None,
        },
    }

    if hf_math_lua_path is not None:
        ml = _load_json(hf_math_lua_path)
        if ml:
            tasks = ml.get("tasks", {})
            row["metrics"]["mbpp_lua_pass1"] = tasks.get("mbpp-lua", {}).get("score")
            row["metrics"]["humaneval_lua_pass1"] = tasks.get("humaneval-lua", {}).get("score")
            row["metrics"]["bbh_avg"] = ml.get("domains", {}).get("logic")

    if hf_prontoqa_path is not None:
        pq = _load_json(hf_prontoqa_path)
        if pq:
            row["metrics"]["prontoqa_45_paired"] = pq.get("paired_acc_4_and_5_hop", pq.get("paired_acc"))

    return row


def extract_hula_row(
    *,
    name: str,
    stage: str = "base",
    pretrain_tok_b: float = 1.0,
    params_m: float | None = None,
    lm_eval_path: Path | None = None,
    math_lua_path: Path | None = None,
    humaneval_lua_path: Path | None = None,
    math500_path: Path | None = None,
    prontoqa_path: Path | None = None,
) -> dict[str, Any]:
    lm = _load_json(lm_eval_path)
    ml = _load_json(math_lua_path)
    he = _load_json(humaneval_lua_path)
    m5 = _load_json(math500_path)
    pq = _load_json(prontoqa_path)

    inferred_params = params_m
    if inferred_params is None:
        for src in (lm, m5, ml):
            if src and src.get("parameters"):
                inferred_params = round(float(src["parameters"]) / 1e6, 2)
                break

    lm_res = (lm or {}).get("results", {})
    ml_tasks = (ml or {}).get("tasks", {})
    he_tasks = (he or {}).get("tasks", {})

    metrics: dict[str, float | None] = {
        "gsm8k_pass1": ml_tasks.get("gsm8k", {}).get("score"),
        "gsm8k_maj8": ml_tasks.get("gsm8k", {}).get("maj_at_8"),
        "math500_pass1": (m5 or {}).get("pass_at_1"),
        "math500_maj4": (m5 or {}).get("maj_at_4"),
        "math500_maj8": (m5 or {}).get("maj_at_8"),
        "math500_pass8": (m5 or {}).get("pass_at_8"),
        "arc_challenge_norm": lm_res.get("arc_challenge", {}).get("acc_norm"),
        "arc_challenge_acc": lm_res.get("arc_challenge", {}).get("acc"),
        "arc_easy_acc": lm_res.get("arc_easy", {}).get("acc"),
        "arc_easy_norm": lm_res.get("arc_easy", {}).get("acc_norm"),
        "sciq_acc": lm_res.get("sciq", {}).get("acc"),
        "piqa_acc": lm_res.get("piqa", {}).get("acc"),
        "winogrande_acc": lm_res.get("winogrande", {}).get("acc"),
        "hellaswag_norm": lm_res.get("hellaswag", {}).get("acc_norm"),
        "hellaswag_acc": lm_res.get("hellaswag", {}).get("acc"),
        "mbpp_lua_pass1": ml_tasks.get("mbpp-lua", {}).get("score"),
        "humaneval_lua_pass1": he_tasks.get("humaneval-lua", {}).get("score") or ml_tasks.get("humaneval-lua", {}).get("score"),
        "bbh_avg": (ml or {}).get("domains", {}).get("logic"),
        "prontoqa_45_paired": (pq or {}).get("paired_acc_4_and_5_hop", (pq or {}).get("paired_acc")),
    }
    return {
        "name": name,
        "params_m": inferred_params,
        "pretrain_tok_b": pretrain_tok_b,
        "stage": stage,
        "metrics": metrics,
    }


METRIC_ROWS: list[tuple[str, str, str]] = [
    ("Math", "GSM8K (pass@1)", "gsm8k_pass1"),
    ("Math", "GSM8K (maj@8)", "gsm8k_maj8"),
    ("Math", "MATH-500 (pass@1)", "math500_pass1"),
    ("Math", "MATH-500 (maj@4)", "math500_maj4"),
    ("Math", "MATH-500 (maj@8)", "math500_maj8"),
    ("Math", "MATH-500 (pass@8)", "math500_pass8"),
    ("Coding / Logic", "MBPP-Lua (pass@1)", "mbpp_lua_pass1"),
    ("Coding / Logic", "HumanEval-Lua (pass@1)", "humaneval_lua_pass1"),
    ("Coding / Logic", "BBH Logic (3-task avg)", "bbh_avg"),
    ("Coding / Logic", "PrOntoQA (4+5-hop paired)", "prontoqa_45_paired"),
    ("0-Shot lm-eval", "ARC-Challenge (acc_norm)", "arc_challenge_norm"),
    ("0-Shot lm-eval", "ARC-Easy (acc)", "arc_easy_acc"),
    ("0-Shot lm-eval", "SciQ (acc)", "sciq_acc"),
    ("0-Shot lm-eval", "PIQA (acc)", "piqa_acc"),
    ("0-Shot lm-eval", "WinoGrande (acc)", "winogrande_acc"),
    ("0-Shot lm-eval", "HellaSwag (acc_norm)", "hellaswag_norm"),
]


def render_comparison_markdown(si1: dict[str, Any], candidates: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Hula vs. Superintelligence-1 Benchmark Comparison", ""]
    lines.append("## Model & Compute Context")
    lines.append("| Model | Params | Pretrain Tokens | Stage |")
    lines.append("|---|---:|---:|---|")
    for m in [si1, *candidates]:
        pm = f"{m['params_m']:.2f}M" if m.get("params_m") is not None else "—"
        pt = f"{m['pretrain_tok_b']:.2f}B" if m.get("pretrain_tok_b") is not None else "—"
        lines.append(f"| **{m['name']}** | {pm} | {pt} | {m['stage']} |")

    lines.append("")
    lines.append("## Benchmark Scores")
    hdr = ["Area", "Benchmark", si1["name"]]
    for c in candidates:
        hdr.append(c["name"])
        hdr.append(f"Δ vs SI-1 ({c['name']})")
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "|".join(["---", "---", "---:"] + ["---:", "---:"] * len(candidates)) + "|")

    for area, label, key in METRIC_ROWS:
        base_val = si1["metrics"].get(key)
        cells = [area, label, _fmt_pct(base_val)]
        for c in candidates:
            cv = c["metrics"].get(key)
            cells.append(_fmt_pct(cv))
            cells.append(_fmt_delta(cv, base_val))
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"
