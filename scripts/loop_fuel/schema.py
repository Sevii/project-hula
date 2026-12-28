"""Versioned row and lockstep-pair contracts shared by builders and auditors."""

from __future__ import annotations

import hashlib
import json
from itertools import pairwise
from pathlib import Path

from scripts.prepare_icot_data import render_icot_target

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / "data/lua_sft/tokenizer.json"
TOKENIZER_SHA = "de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d"
PRONTO = ROOT / "data/prontoqa/100k_v1/full"
LUA_EVAL = ROOT / "data/loop_fuel/lua_eval_v1/eval"
PILOT = ROOT / "data/loop_fuel/pilot_10k_v2"
PILOT_PROFILE = "pilot_10k"
BRIDGE = "bridge_220k"
RELEASE = "release_1_2m"
RELEASE_SMOKE = "release_smoke_20k"
PROFILE_PATHS = {
    PILOT_PROFILE: PILOT,
    BRIDGE: PILOT.parent / BRIDGE,
    RELEASE: PILOT.parent / "release_v1",
    RELEASE_SMOKE: PILOT.parent / RELEASE_SMOKE,
}
LUA = "lua_exec_trace"
MATH = "word_math_steps"
AUTOMATA = "state_automata"
LOGIC = "syllogism_multi_template"
TRACKING = "entity_tracking_swaps"
POINTER = "pointer_chasing_trace"
BOOL = "bool_expr_tree"
CONSTRAINTS = "order_constraints"
CODE_PLAN = "lua_plan_to_code"
CODE_TRACE = "code_trace_to_output"
# Release shares and percentage of individual rows belonging to pairs.
FAMILIES = {
    LUA: ("state_machine", 15, 40),
    MATH: ("state_machine", 10, 40),
    AUTOMATA: ("state_machine", 5, 0),
    LOGIC: ("memory_lookup", 14, 100),
    TRACKING: ("memory_lookup", 8, 50),
    POINTER: ("memory_lookup", 8, 50),
    BOOL: ("tree_reduction", 10, 50),
    CONSTRAINTS: ("tree_reduction", 10, 50),
    CODE_PLAN: ("code_planning", 12, 0),
    CODE_TRACE: ("code_planning", 8, 0),
}
PILOT_FAMILIES = (LOGIC, POINTER, BOOL, MATH, LUA)
RELEASE_FAMILIES = tuple(FAMILIES)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()[:32]


def record(family, depth, template, prompt, trace, answer, *, verifier=None, **extra):
    row = dict(
        family=family,
        primitive=FAMILIES[family][0],
        depth=depth,
        template_id=template,
        prompt=prompt,
        trace=trace,
        answer=answer,
        verifier=verifier or ("lua_wasm_v1" if family == LUA else "exact_python_v1"),
        split="train",
        **extra,
    )
    return dict(row, record_id=fingerprint(row), pair_id=None)


def group(a, b=None):
    if b is None:
        return a
    pair_id = fingerprint(sorted([a["record_id"], b["record_id"]]))
    return {
        "pair_id": pair_id,
        "family": a["family"],
        "depth": a["depth"],
        "a": dict(a, pair_id=pair_id),
        "b": dict(b, pair_id=pair_id),
    }


def sides(item):
    return (item["a"], item["b"]) if "a" in item else (item,)


def with_split(item, split):
    """The split participates in both row and pair fingerprints."""

    def assign(row):
        body = {k: v for k, v in row.items() if k not in ("record_id", "pair_id")}
        body["split"] = split
        return dict(body, record_id=fingerprint(body), pair_id=None)

    return group(*(assign(row) for row in sides(item)))


def lengths(row, tok):
    """Count segmented encodings exactly as the trainer does, including EOS."""

    def size(text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    p, trace, answer = row["prompt"], row["trace"], row["answer"]
    check(
        isinstance(p, str) and p.strip() and isinstance(answer, str) and answer.strip(),
        "empty prompt/answer",
    )
    check(isinstance(trace, list) and trace, "empty trace")
    for step in trace:
        check(
            isinstance(step, str)
            and step.strip() == step
            and "\n" not in step
            and " |" not in step
            and "->" not in step
            and 2 <= size(step) <= 6,
            f"invalid compact step: {step!r}",
        )
    check(all("<|" not in s for s in (p, answer, *trace)), "embedded special token")
    check(
        render_icot_target(trace, answer, len(trace)) == ("", answer), "zero-CoT parity"
    )
    prompt_len = size(p)
    direct = prompt_len + size(answer) + 1
    widths = tuple(
        direct + size(render_icot_target(trace, answer, d)[0])
        for d in range(len(trace))
    ) + (direct,)
    max_limit = 1024 if row["family"] == POINTER else 512
    check(max(widths) <= max_limit, f"length exceeds {max_limit} tokens")
    check(all(x > y for x, y in pairwise(widths)), "non-decreasing drop length")
    return prompt_len, widths


def validate(item, tok, *, split="train"):
    rows = sides(item)
    sizes = []
    for row in rows:
        check(
            row["family"] in FAMILIES
            and row["primitive"] == FAMILIES[row["family"]][0],
            "invalid family",
        )
        check(type(row["depth"]) is int and row["depth"] > 0, "invalid depth")
        check(
            row["split"] == split
            and isinstance(row["template_id"], str)
            and row["template_id"],
            "split/template",
        )
        body = {k: v for k, v in row.items() if k not in ("record_id", "pair_id")}
        check(row["record_id"] == fingerprint(body), "record_id mismatch")
        sizes.append(lengths(row, tok))
    if len(rows) == 1:
        check(item["pair_id"] is None and "b" not in item, "orphan twin")
    else:
        a, b = rows
        check(item == group(a, b), "invalid pair envelope or pair_id")
        for key in ("family", "depth", "template_id"):
            check(a[key] == b[key], f"mismatched {key}")
        check(
            a["prompt"] != b["prompt"] and a["answer"] != b["answer"],
            "pair must flip answer",
        )
        check(len(a["trace"]) == len(b["trace"]), "unequal trace length")
        check(
            abs(len(a["prompt"].split()) - len(b["prompt"].split())) <= 1,
            "word count mismatch",
        )
        (pa, wa), (pb, wb) = sizes
        check(abs(pa - pb) <= 2, "prompt token length mismatch")
        for d, (x, y) in enumerate(zip(wa, wb, strict=True)):
            check(abs(x - y) <= 2, f"token length mismatch at drop {d}")
    return [(prompt, widths[-1], widths[0]) for prompt, widths in sizes]
