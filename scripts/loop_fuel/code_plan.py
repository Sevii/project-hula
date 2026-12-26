"""Primitive D: `lua_plan_to_code` and `code_trace_to_output` builders + WASM/AST verifiers."""

from __future__ import annotations

import ast
import json
import operator
import re

from .lua import run_batch
from .schema import check, record

CODE_PLAN = "lua_plan_to_code"
CODE_TRACE = "code_trace_to_output"

FN_PREFIXES = (
    "calc", "eval", "proc", "scan", "fold", "find", "make", "pick",
    "step", "fuse", "pack", "trim", "mix", "run", "map", "agg",
)
FN_NOUNS = (
    "vals", "nums", "list", "rows", "data", "seq", "vec", "arr",
    "grid", "pair", "span", "band", "line", "slot", "term", "item",
)
ARG_NAMES = ("xs", "arr", "nums", "vals", "seq", "tbl", "a", "b", "k", "m", "n", "lo", "hi")

PLAN_TEMPLATES = (
    "arr_sum_cond",
    "arr_count_range",
    "arr_max_shift",
    "arr_min_shift",
    "arr_weighted_sum",
    "arr_filter_scale",
    "arr_dot_prod",
    "arr_prefix_max",
    "math_clamp_affine",
    "math_step_loop",
    "str_count_char",
    "tbl_lookup_default",
)

TRACE_TEMPLATES = ("lua_expr", "py_expr")


def _safe_fn_name(rng, idx: int) -> str:
    return f"{rng.choice(FN_PREFIXES)}_{rng.choice(FN_NOUNS)}_{idx % 997}"


def generate_lua_plan_candidate(rng, template_id: str, idx: int):
    """Build one procedural Lua 5.4 function synthesis item + >=3 unit assertions.

    Returns `(record_dict, test_harness_lua_code)` for batch verification in pinned `lua.wasm`.
    """
    fn = _safe_fn_name(rng, idx)
    xs = rng.choice(("xs", "arr", "nums", "vals", "seq"))
    s = rng.choice(("s", "acc", "res", "tot"))
    i = rng.choice(("i", "idx", "j"))

    if template_id == "arr_sum_cond":
        rem = rng.choice((0, 1))
        div = rng.choice((2, 3))
        bias = rng.randint(0, 5)
        cond_txt = f"divisible by {div}" if rem == 0 else f"equal to {rem} mod {div}"
        prompt = (
            f"-- Return {bias} plus the sum of elements in {xs} {cond_txt}.\n"
            f"local function {fn}({xs})\n"
        )
        trace = [f"{s}={bias}", "for 1..n", f"mod {div}=={rem}", f"ret {s}"]
        body = (
            f"  local {s} = {bias}\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    if {xs}[{i}] % {div} == {rem} then\n"
            f"      {s} = {s} + {xs}[{i}]\n"
            f"    end\n"
            f"  end\n"
            f"  return {s}\n"
            f"end"
        )
        cases = [([rng.randint(1, 15) for _ in range(rng.randint(3, 6))]) for _ in range(4)]
        tests = [
            f"assert({fn}({{{', '.join(map(str, c))}}}) == {bias + sum(v for v in c if v % div == rem)})"
            for c in cases
        ]

    elif template_id == "arr_count_range":
        lo = rng.randint(1, 8)
        hi = lo + rng.randint(3, 10)
        prompt = (
            f"-- Count how many elements in {xs} lie between {lo} and {hi} inclusive.\n"
            f"local function {fn}({xs})\n"
        )
        trace = [f"{s}=0", "for 1..n", "in range", f"ret {s}"]
        body = (
            f"  local {s} = 0\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    if {xs}[{i}] >= {lo} and {xs}[{i}] <= {hi} then\n"
            f"      {s} = {s} + 1\n"
            f"    end\n"
            f"  end\n"
            f"  return {s}\n"
            f"end"
        )
        cases = [[rng.randint(0, 20) for _ in range(rng.randint(4, 7))] for _ in range(4)]
        tests = [
            f"assert({fn}({{{', '.join(map(str, c))}}}) == {sum(1 for v in c if lo <= v <= hi)})"
            for c in cases
        ]

    elif template_id == "arr_max_shift":
        shift = rng.randint(-4, 6)
        prompt = (
            f"-- Return the maximum value in non-empty table {xs}, shifted by {shift}.\n"
            f"local function {fn}({xs})\n"
        )
        trace = [f"{s}=x[1]", "for 2..n", f"if >{s}", f"ret {s}"]
        body = (
            f"  local {s} = {xs}[1]\n"
            f"  for {i} = 2, #{xs} do\n"
            f"    if {xs}[{i}] > {s} then\n"
            f"      {s} = {xs}[{i}]\n"
            f"    end\n"
            f"  end\n"
            f"  return {s} + ({shift})\n"
            f"end"
        )
        cases = [[rng.randint(-10, 20) for _ in range(rng.randint(3, 6))] for _ in range(4)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {max(c) + shift})" for c in cases]

    elif template_id == "arr_min_shift":
        mult = rng.randint(2, 4)
        prompt = (
            f"-- Return {mult} times the minimum value in non-empty table {xs}.\n"
            f"local function {fn}({xs})\n"
        )
        trace = [f"{s}=x[1]", "for 2..n", f"if <{s}", f"ret {s}"]
        body = (
            f"  local {s} = {xs}[1]\n"
            f"  for {i} = 2, #{xs} do\n"
            f"    if {xs}[{i}] < {s} then\n"
            f"      {s} = {xs}[{i}]\n"
            f"    end\n"
            f"  end\n"
            f"  return {s} * {mult}\n"
            f"end"
        )
        cases = [[rng.randint(-10, 20) for _ in range(rng.randint(3, 6))] for _ in range(4)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {min(c) * mult})" for c in cases]

    elif template_id == "arr_weighted_sum":
        scale = rng.randint(1, 3)
        prompt = (
            f"-- Return the sum of ({scale} * i * {xs}[i]) for 1-based index i.\n"
            f"local function {fn}({xs})\n"
        )
        trace = [f"{s}=0", "for 1..n", f"mul {scale}*i", f"ret {s}"]
        body = (
            f"  local {s} = 0\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    {s} = {s} + {scale} * {i} * {xs}[{i}]\n"
            f"  end\n"
            f"  return {s}\n"
            f"end"
        )
        cases = [[rng.randint(-5, 12) for _ in range(rng.randint(3, 5))] for _ in range(4)]
        tests = [
            f"assert({fn}({{{', '.join(map(str, c))}}}) == {sum(scale * (k + 1) * v for k, v in enumerate(c))})"
            for c in cases
        ]

    elif template_id == "arr_filter_scale":
        thr = rng.randint(2, 9)
        mul = rng.randint(2, 4)
        prompt = (
            f"-- Return a new table containing {mul} * v for each v in {xs} with v > {thr}.\n"
            f"local function {fn}({xs})\n"
        )
        trace = [f"{s}={{}}", "for 1..n", f"if >{thr}", f"ret {s}"]
        body = (
            f"  local {s} = {{}}\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    if {xs}[{i}] > {thr} then\n"
            f"      {s}[#{s} + 1] = {xs}[{i}] * {mul}\n"
            f"    end\n"
            f"  end\n"
            f"  return {s}\n"
            f"end"
        )
        cases = [[rng.randint(0, 15) for _ in range(rng.randint(4, 6))] for _ in range(4)]
        tests = []
        for c in cases:
            exp = [v * mul for v in c if v > thr]
            check_expr = f"local r = {fn}({{{', '.join(map(str, c))}}}); assert(#r == {len(exp)})"
            for k, ev in enumerate(exp, 1):
                check_expr += f"; assert(r[{k}] == {ev})"
            tests.append(f"do {check_expr} end")

    elif template_id == "arr_dot_prod":
        ys = "ys" if xs != "ys" else "bs"
        bias = rng.randint(-3, 5)
        prompt = (
            f"-- Return {bias} plus the dot product of equal-length tables {xs} and {ys}.\n"
            f"local function {fn}({xs}, {ys})\n"
        )
        trace = [f"{s}={bias}", "for 1..n", "add x*y", f"ret {s}"]
        body = (
            f"  local {s} = {bias}\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    {s} = {s} + {xs}[{i}] * {ys}[{i}]\n"
            f"  end\n"
            f"  return {s}\n"
            f"end"
        )
        tests = []
        for _ in range(4):
            ln = rng.randint(3, 5)
            ca = [rng.randint(-5, 8) for _ in range(ln)]
            cb = [rng.randint(-5, 8) for _ in range(ln)]
            exp = bias + sum(u * v for u, v in zip(ca, cb))
            tests.append(f"assert({fn}({{{', '.join(map(str, ca))}}}, {{{', '.join(map(str, cb))}}}) == {exp})")

    elif template_id == "arr_prefix_max":
        prompt = (
            f"-- Return the sum of running prefix maxima of non-empty table {xs}.\n"
            f"local function {fn}({xs})\n"
        )
        trace = ["m=x[1]", f"{s}=m", "for 2..n", f"ret {s}"]
        body = (
            f"  local m = {xs}[1]\n"
            f"  local {s} = m\n"
            f"  for {i} = 2, #{xs} do\n"
            f"    if {xs}[{i}] > m then m = {xs}[{i}] end\n"
            f"    {s} = {s} + m\n"
            f"  end\n"
            f"  return {s}\n"
            f"end"
        )
        cases = [[rng.randint(1, 15) for _ in range(rng.randint(3, 6))] for _ in range(4)]
        tests = []
        for c in cases:
            m_val = c[0]
            tot = m_val
            for v in c[1:]:
                if v > m_val:
                    m_val = v
                tot += m_val
            tests.append(f"assert({fn}({{{', '.join(map(str, c))}}}) == {tot})")

    elif template_id == "math_clamp_affine":
        a_coef = rng.randint(2, 5)
        b_coef = rng.randint(-6, 8)
        lo = rng.randint(0, 10)
        hi = lo + rng.randint(10, 25)
        x = rng.choice(("x", "v", "n"))
        prompt = (
            f"-- Compute {a_coef} * {x} + ({b_coef}), then clamp the result to [{lo}, {hi}].\n"
            f"local function {fn}({x})\n"
        )
        trace = [f"{s}=ax+b", "clamp lo", "clamp hi", f"ret {s}"]
        body = (
            f"  local {s} = {a_coef} * {x} + ({b_coef})\n"
            f"  if {s} < {lo} then return {lo} end\n"
            f"  if {s} > {hi} then return {hi} end\n"
            f"  return {s}\n"
            f"end"
        )
        tests = []
        for xv in (rng.randint(-5, 0), rng.randint(1, 5), rng.randint(6, 12), rng.randint(15, 25)):
            val = max(lo, min(hi, a_coef * xv + b_coef))
            tests.append(f"assert({fn}({xv}) == {val})")

    elif template_id == "math_step_loop":
        step = rng.choice((1, 2))
        add_c = rng.randint(1, 5)
        n_arg = rng.choice(("n", "k", "m"))
        prompt = (
            f"-- Return the sum of (i + {add_c}) for i from 1 to {n_arg} stepping by {step}.\n"
            f"local function {fn}({n_arg})\n"
        )
        trace = [f"{s}=0", f"step {step}", f"add i+{add_c}", f"ret {s}"]
        body = (
            f"  local {s} = 0\n"
            f"  for {i} = 1, {n_arg}, {step} do\n"
            f"    {s} = {s} + {i} + {add_c}\n"
            f"  end\n"
            f"  return {s}\n"
            f"end"
        )
        tests = []
        for nv in (1, rng.randint(3, 5), rng.randint(6, 9), rng.randint(10, 13)):
            exp = sum(v + add_c for v in range(1, nv + 1, step))
            tests.append(f"assert({fn}({nv}) == {exp})")

    elif template_id == "str_count_char":
        ch = rng.choice(("a", "e", "o", "x", "z", "k"))
        str_arg = rng.choice(("str", "txt", "word"))
        prompt = (
            f"-- Count occurrences of character '{ch}' in string {str_arg}.\n"
            f"local function {fn}({str_arg})\n"
        )
        trace = [f"{s}=0", "for 1..n", f"eq '{ch}'", f"ret {s}"]
        body = (
            f"  local {s} = 0\n"
            f"  for {i} = 1, #{str_arg} do\n"
            f"    if string.sub({str_arg}, {i}, {i}) == \"{ch}\" then\n"
            f"      {s} = {s} + 1\n"
            f"    end\n"
            f"  end\n"
            f"  return {s}\n"
            f"end"
        )
        samples = [
            ch * 2 + "bc",
            "mn" + ch + "p" + ch + ch,
            "bdfgh",
            ch + "q" + ch,
        ]
        tests = [f'assert({fn}("{sv}") == {sv.count(ch)})' for sv in samples]

    elif template_id == "tbl_lookup_default":
        default_v = rng.randint(0, 9)
        bonus = rng.randint(1, 5)
        t_arg = rng.choice(("tbl", "map", "dict"))
        k_arg = rng.choice(("key", "k", "id"))
        prompt = (
            f"-- Return ({t_arg}[{k_arg}] + {bonus}) if present, otherwise {default_v}.\n"
            f"local function {fn}({t_arg}, {k_arg})\n"
        )
        trace = ["v=t[k]", "if nil", f"ret v+{bonus}"]
        body = (
            f"  local v = {t_arg}[{k_arg}]\n"
            f"  if v == nil then return {default_v} end\n"
            f"  return v + {bonus}\n"
            f"end"
        )
        tests = [
            f'assert({fn}({{a=3, b=7}}, "a") == {3 + bonus})',
            f'assert({fn}({{a=3, b=7}}, "b") == {7 + bonus})',
            f'assert({fn}({{a=3, b=7}}, "z") == {default_v})',
            f'assert({fn}({{}}, "a") == {default_v})',
        ]
    else:
        raise ValueError(f"unknown lua_plan_to_code template: {template_id}")

    rec = record(
        CODE_PLAN,
        len(trace),
        template_id,
        prompt,
        trace,
        body,
        verifier="lua_wasm_v1",
        tests=tests,
    )
    harness = f"{prompt}{body}\n" + "\n".join(tests) + "\nreturn 1"
    return rec, harness


def verify_lua_plan_batch(items_with_harnesses: list[tuple[dict, str]]) -> list[dict]:
    """Execute every synthesized Lua function + unit tests in pinned `data/lua_sft/lua.wasm`."""
    jobs = [{"code": h, "expected": "1"} for _, h in items_with_harnesses]
    run_batch(jobs)
    return [rec for rec, _ in items_with_harnesses]


def verify_lua_plan_records(records: list[dict]) -> int:
    """Replay `lua_plan_to_code` records from disk in pinned `data/lua_sft/lua.wasm`."""
    jobs = []
    for rec in records:
        tests = rec.get("tests")
        check(isinstance(tests, list) and len(tests) >= 3, "missing lua_plan unit tests")
        harness = f"{rec['prompt']}{rec['answer']}\n" + "\n".join(tests) + "\nreturn 1"
        jobs.append({"code": harness, "expected": "1"})
    if jobs:
        run_batch(jobs)
    return len(jobs)


# --- Family 10: `code_trace_to_output` (1-line Lua & Python expression evaluation) ---

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _eval_py_expr_with_trace(expr: str) -> tuple[int, list[str]]:
    """Safe AST evaluator emitting compact bottom-up evaluation steps (no host eval/exec!)."""
    tree = ast.parse(expr, mode="eval").body
    trace: list[str] = []

    def visit(node) -> int:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = visit(node.operand)
            return -v
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            lv = visit(node.left)
            rv = visit(node.right)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                check(rv != 0, "zero divisor")
            res = _SAFE_BINOPS[type(node.op)](lv, rv)
            trace.append(f"={res}")
            return res
        raise ValueError(f"Unsupported AST node: {ast.dump(node)}")

    val = visit(tree)
    return val, trace


def generate_code_trace_candidate(rng, template_id: str):
    """Generate a 1-line Lua or Python arithmetic expression with compact bottom-up trace."""
    n_ops = rng.randint(2, 4)
    # Build nested expression tree with small integers so every trace step stays 2..6 tokens
    a = rng.randint(1, 9)
    b = rng.randint(1, 9)
    op1 = rng.choice(("+", "-", "*"))
    expr = f"({a} {op1} {b})"
    for _ in range(n_ops - 1):
        c = rng.randint(2, 7)
        op = rng.choice(("+", "-", "*", "//", "%"))
        if rng.random() < 0.5 or op in ("//", "%"):
            expr = f"({expr} {op} {c})"
        else:
            expr = f"({c} {op} {expr})"

    val, trace = _eval_py_expr_with_trace(expr)
    check(2 <= len(trace) <= 4 and -200 <= val <= 200, "expression out of bounds")
    if template_id == "lua_expr":
        prompt = f"Lua: return {expr}\nOutput:"
        rec = record(CODE_TRACE, len(trace), "lua_expr", prompt, trace, f" {val}", verifier="lua_wasm_v1")
        return rec, f"return {expr}"
    if template_id == "py_expr":
        prompt = f"Python: {expr}\nOutput:"
        rec = record(CODE_TRACE, len(trace), "py_expr", prompt, trace, f" {val}", verifier="exact_python_v1")
        return rec, None
    raise ValueError(f"unknown code_trace template: {template_id}")


def solve_code_trace(prompt: str):
    """Re-solve a `code_trace_to_output` prompt safely without host eval/exec."""
    if m := re.fullmatch(r"Lua: return (.+)\nOutput:", prompt):
        val, trace = _eval_py_expr_with_trace(m[1])
        return record(CODE_TRACE, len(trace), "lua_expr", prompt, trace, f" {val}", verifier="lua_wasm_v1"), m[1]
    if m := re.fullmatch(r"Python: (.+)\nOutput:", prompt):
        val, trace = _eval_py_expr_with_trace(m[1])
        return record(CODE_TRACE, len(trace), "py_expr", prompt, trace, f" {val}", verifier="exact_python_v1"), m[1]
    raise ValueError(f"unrecognized code_trace prompt: {prompt!r}")
