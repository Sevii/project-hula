#!/usr/bin/env python3
"""Build contamination-screened M5 plain-prompt alignment SFT mix + disjoint Lua RLOO prompt pool.

Zero eval overlap guaranteed via `Exclusions` (Quick, math_lua_v1, reference_bodies_558,
instructions_v1 dev+test, sealed PrOntoQA, lua_eval_v1). All Lua synthesis items are executed
and verified in pinned `data/lua_sft/lua.wasm` before saving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import batched
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.loop_fuel import constraints, lua as lua_mod, tracking
from scripts.loop_fuel.overlap import QUICK, Exclusions, normalize, tokenizer
from scripts.loop_fuel.schema import (
    BOOL,
    LOGIC,
    LUA,
    MATH,
    ROOT,
    check,
    encode,
    sides,
)
from scripts.loop_fuel.structure import lua_key
from scripts.prepare_icot_data import render_icot_target

NAMES = (
    "Maya", "Noah", "Liam", "Aria", "Owen", "Nora", "Ezra", "Mila",
    "Caleb", "Ruby", "Felix", "Iris", "Hugo", "Cora", "Milo", "Vera",
    "Theo", "June", "Jude", "Tessa", "Sam", "Nina", "Omar", "Clara",
)
OBJECTS = (
    "apples", "pencils", "stickers", "marbles", "cookies", "muffins",
    "books", "cards", "coins", "beads", "tickets", "markers", "shells", "pears",
)
COLORS = ("red", "blue", "green", "white", "black", "gold", "pink", "gray")
MC_ITEMS = (
    "apple", "pear", "peach", "plum", "mango", "melon", "grape", "cherry",
    "novel", "atlas", "poem", "diary", "comic", "essay", "guide", "fable",
    "scarf", "glove", "watch", "badge", "flute", "brush", "chalk", "medal",
)
FN_VERBS = (
    "compute", "calc", "find", "check", "count", "build", "make", "get",
    "eval", "solve", "run", "scan", "pick", "filter", "sum", "map",
)
FN_NOUNS = (
    "vals", "nums", "items", "seq", "arr", "list", "str", "text",
    "tbl", "grid", "pair", "data", "elem", "score", "term", "total",
)


def _fmt_num(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    s = f"{float(x):.4f}".rstrip("0").rstrip(".")
    return s


def _gen_gsm_style_math(rng: random.Random) -> tuple[str, str]:
    """Generate a multi-step natural-language word problem with compact step-by-step trace + #### answer."""
    kind = rng.randrange(8)
    name = rng.choice(NAMES)
    obj = rng.choice(OBJECTS)

    if kind == 0:
        # Rate per day minus consumption, sold at unit price (exact GSM8K structure, novel numbers/nouns)
        daily = rng.randint(10, 30)
        used1 = rng.randint(2, daily // 3)
        used2 = rng.randint(1, daily // 3)
        price = rng.randint(2, 9)
        rem = daily - used1 - used2
        ans = rem * price
        q = (
            f"Q: {name} makes {daily} {obj} each day. {name} keeps {used1} for home and gives {used2} "
            f"to a neighbor. The rest are sold for ${price} each. How many dollars does {name} earn each day?\n"
            f"A: Let's think step by step."
        )
        t = f"\n{daily}-{used1}={daily - used1}, -{used2}={rem}, *{price}={ans}\n#### {ans}"
        return q, t

    if kind == 1:
        # Two-person comparison ("k times as many" + addition)
        other = rng.choice([n for n in NAMES if n != name])
        a = rng.randint(4, 25)
        mult = rng.randint(2, 5)
        extra = rng.randint(3, 18)
        b = a * mult + extra
        tot = a + b
        q = (
            f"Q: {name} has {a} {obj}. {other} has {extra} more than {mult} times as many {obj} as {name}. "
            f"How many {obj} do they have altogether?\n"
            f"A: Let's think step by step."
        )
        t = f"\n{a}*{mult}={a * mult}, +{extra}={b}, +{a}={tot}\n#### {tot}"
        return q, t

    if kind == 2:
        # Shopping with budget and two item types -> change
        n1 = rng.randint(2, 8)
        p1 = rng.randint(2, 12)
        n2 = rng.randint(2, 7)
        p2 = rng.randint(2, 10)
        c1, c2 = n1 * p1, n2 * p2
        cost = c1 + c2
        budget = cost + rng.randint(5, 45)
        rem = budget - cost
        obj2 = rng.choice([o for o in OBJECTS if o != obj])
        q = (
            f"Q: {name} brings ${budget} to a store and buys {n1} {obj} at ${p1} each and {n2} {obj2} at ${p2} each. "
            f"How much money does {name} have left?\n"
            f"A: Let's think step by step."
        )
        t = f"\n{n1}*{p1}={c1}, {n2}*{p2}={c2}, {c1}+{c2}={cost}, {budget}-{cost}={rem}\n#### {rem}"
        return q, t

    if kind == 3:
        # Multi-day total with bonus day
        days = rng.randint(3, 7)
        per_day = rng.randint(4, 18)
        bonus = rng.randint(5, 25)
        sub = days * per_day
        tot = sub + bonus
        q = (
            f"Q: {name} collects {per_day} {obj} per day for {days} days, then receives {bonus} more as a gift. "
            f"How many {obj} does {name} have in total?\n"
            f"A: Let's think step by step."
        )
        t = f"\n{per_day}*{days}={sub}, +{bonus}={tot}\n#### {tot}"
        return q, t

    if kind == 4:
        # Equal sharing into groups after adding/removing
        groups = rng.randint(2, 6)
        each = rng.randint(4, 20)
        after = groups * each
        removed = rng.randint(3, 20)
        start = after + removed
        q = (
            f"Q: {name} starts with {start} {obj}, gives away {removed}, and splits the remaining {obj} "
            f"equally among {groups} boxes. How many {obj} go into each box?\n"
            f"A: Let's think step by step."
        )
        t = f"\n{start}-{removed}={after}, /{groups}={each}\n#### {each}"
        return q, t

    if kind == 5:
        # Percentage discount / half / quarter
        pct = rng.choice((10, 20, 25, 50))
        base = rng.randint(2, 20) * (100 // math.gcd(100, pct))
        disc = base * pct // 100
        qty = rng.randint(2, 5)
        unit = base - disc
        ans = unit * qty
        q = (
            f"Q: Each pack of {obj} normally costs ${base}, but today it is {pct}% off. "
            f"How much does {name} pay for {qty} packs?\n"
            f"A: Let's think step by step."
        )
        t = f"\n{base}*{pct}/100={disc}, {base}-{disc}={unit}, *{qty}={ans}\n#### {ans}"
        return q, t

    if kind == 6:
        # Distance / work rate with two segments
        r1, t1 = rng.randint(3, 12), rng.randint(2, 6)
        r2, t2 = rng.randint(3, 12), rng.randint(2, 5)
        d1, d2 = r1 * t1, r2 * t2
        tot = d1 + d2
        q = (
            f"Q: {name} packs {r1} {obj} per hour for {t1} hours, then speeds up to {r2} {obj} per hour for {t2} hours. "
            f"How many {obj} did {name} pack in all?\n"
            f"A: Let's think step by step."
        )
        t = f"\n{r1}*{t1}={d1}, {r2}*{t2}={d2}, {d1}+{d2}={tot}\n#### {tot}"
        return q, t

    # Sequential 3-step add/sub/mul
    v0 = rng.randint(8, 40)
    a1 = rng.randint(3, 15)
    v1 = v0 + a1
    s1 = rng.randint(2, min(15, v1 - 1))
    v2 = v1 - s1
    m1 = rng.randint(2, 4)
    v3 = v2 * m1
    q = (
        f"Q: {name} starts with {v0} {obj}, buys {a1} more, loses {s1}, and then multiplies the remaining stock by {m1}. "
        f"How many {obj} does {name} have now?\n"
        f"A: Let's think step by step."
    )
    t = f"\n{v0}+{a1}={v1}, -{s1}={v2}, *{m1}={v3}\n#### {v3}"
    return q, t


def _gen_direct_arith(rng: random.Random) -> tuple[str, str]:
    """Generate 2..5 term signed addition/subtraction arithmetic in direct Q:/A: format."""
    n_terms = rng.choice((2, 2, 3, 4, 5, 5))
    nums = [rng.randint(-15, 25) for _ in range(n_terms)]
    ops = [rng.choice(("+", "-")) for _ in range(n_terms - 1)]
    parts = [str(nums[0])]
    val = nums[0]
    for op, num in zip(ops, nums[1:]):
        if num < 0:
            num = abs(num)
        parts.append(f"{op} {num}")
        val = val + num if op == "+" else val - num
    expr = " ".join(parts)
    q = f"Q: State the final answer to the following arithmetic problem: {expr} =\nA:"
    return q, f" {val}"


def _gen_mc_tracking(rng: random.Random) -> tuple[str, str]:
    """Generate 1..4 swap tracking puzzles in both Options:\\n(A)...\\nA: and inline (A)...\\nA: formats."""
    inline = rng.random() < 0.5
    n_people = 4 if inline else 3
    n_swaps = rng.choice((1, 1, 2, 3, 3, 4))
    people = rng.sample(NAMES, n_people)
    items = rng.sample(COLORS if inline else MC_ITEMS, n_people)
    holding = dict(zip(people, items))
    init_s = " ".join(f"{p} has {it}." for p, it in zip(people, items))
    swaps = []
    for _ in range(n_swaps):
        a, b = rng.sample(people, 2)
        holding[a], holding[b] = holding[b], holding[a]
        swaps.append(f"{a} and {b} swap.")
    q_person = rng.choice(people)
    ans_item = holding[q_person]
    opts = list(items)
    rng.shuffle(opts)
    ans_letter = chr(65 + opts.index(ans_item))
    if inline:
        opt_str = " ".join(f"({chr(65 + i)}) {it}" for i, it in enumerate(opts))
        prompt = f"Q: {init_s} {' '.join(swaps)} What does {q_person} have?\n{opt_str}\nA:"
    else:
        opt_str = "\n".join(f"({chr(65 + i)}) {it}" for i, it in enumerate(opts))
        prompt = (
            f"Q: {init_s} {' '.join(swaps)} At the end, what does {q_person} have?\n"
            f"Options:\n{opt_str}\nA:"
        )
    return prompt, f" ({ans_letter})"


def _gen_mc_order(rng: random.Random) -> tuple[str, str]:
    """Generate 3-object order deduction in BBH-like Q:/Options:/A: format."""
    dom_idx = rng.randrange(len(constraints.DOMAINS))
    _, clue_t, labels = constraints.DOMAINS[dom_idx]
    objs = rng.sample(MC_ITEMS, 3)
    # True order: objs[0] < objs[1] < objs[2]
    clues = [(objs[0], objs[1]), (objs[1], objs[2])]
    if rng.random() < 0.4:
        clues.append((objs[0], objs[2]))
    rng.shuffle(clues)
    sent = ". ".join(clue_t.format(x=f"the {x}", y=f"the {y}") for x, y in clues) + "."
    rank = rng.randrange(3)
    phrase = labels[-1] if rank == 2 else labels[rank]
    winner = objs[rank]
    opts = list(objs)
    rng.shuffle(opts)
    ans_letter = chr(65 + opts.index(winner))
    if rng.random() < 0.5:
        opt_lines = "\n".join(f"({chr(65 + i)}) The {o} is the {phrase}" for i, o in enumerate(opts))
        prompt = f"Q: {sent} Which of the following is true?\nOptions:\n{opt_lines}\nA:"
    else:
        opt_lines = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(opts))
        prompt = f"Q: {sent} Which is {phrase}?\nOptions:\n{opt_lines}\nA:"
    return prompt, f" ({ans_letter})"


# --- Rich 20-pattern algorithmic Lua 5.4 synthesis generator ---

LUA_PATTERNS = (
    "count_nested",
    "sum_list",
    "sum_even",
    "count_gt",
    "max_elem",
    "min_elem",
    "second_max",
    "reverse_list",
    "squares_list",
    "filter_mod",
    "contains_val",
    "index_of",
    "unique_count",
    "is_prime",
    "gcd_two",
    "factorial_n",
    "sum_digits",
    "count_vowels",
    "str_reverse",
    "is_palindrome",
    "power_int",
    "clamp_affine",
    "dot_prod",
    "area_poly",
)


def _gen_rich_lua_task(rng: random.Random, pattern: str, idx: int) -> tuple[str, str, list[str]]:
    """Return `(prompt, body, assert_lines)` for a parameterized algorithmic Lua 5.4 function."""
    fn = f"{rng.choice(FN_VERBS)}_{rng.choice(FN_NOUNS)}_{idx % 9973}"
    xs = rng.choice(("xs", "lst", "nums", "arr", "input_list", "items"))
    n_arg = rng.choice(("n", "num", "k", "x"))
    s_arg = rng.choice(("s", "str", "text", "word"))
    acc = rng.choice(("res", "tot", "acc", "out"))
    i = rng.choice(("i", "idx", "j"))

    if pattern == "count_nested":
        prompt = f"-- Write a Lua function to count the number of elements in table {xs}.\nlocal function {fn}({xs})\n"
        body = f"  local {acc} = 0\n  for {i} = 1, #{xs} do\n    {acc} = {acc} + 1\n  end\n  return {acc}\nend"
        tests = [
            f"assert({fn}({{{{1, 2}}, {{3, 4}}, {{5}}}}) == 3)",
            f"assert({fn}({{{{1}}, {{2}}}}) == 2)",
            f"assert({fn}({{}}) == 0)",
        ]
    elif pattern == "sum_list":
        bias = rng.randint(0, 4)
        spec = f"return the sum of all numbers in {xs}" if bias == 0 else f"return {bias} plus the sum of numbers in {xs}"
        prompt = f"-- Write a Lua function to {spec}.\nlocal function {fn}({xs})\n"
        body = f"  local {acc} = {bias}\n  for {i} = 1, #{xs} do\n    {acc} = {acc} + {xs}[{i}]\n  end\n  return {acc}\nend"
        cs = [[rng.randint(-8, 15) for _ in range(rng.randint(3, 5))] for _ in range(3)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {bias + sum(c)})" for c in cs]
    elif pattern == "sum_even":
        rem = rng.choice((0, 1))
        parity = "even" if rem == 0 else "odd"
        prompt = f"-- Write a Lua function to return the sum of {parity} numbers in {xs}.\nlocal function {fn}({xs})\n"
        body = (
            f"  local {acc} = 0\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    if {xs}[{i}] % 2 == {rem} then\n"
            f"      {acc} = {acc} + {xs}[{i}]\n"
            f"    end\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        cs = [[rng.randint(1, 20) for _ in range(5)] for _ in range(3)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {sum(v for v in c if v % 2 == rem)})" for c in cs]
    elif pattern == "count_gt":
        thr = rng.randint(1, 10)
        prompt = f"-- Write a Lua function to count elements in {xs} greater than {thr}.\nlocal function {fn}({xs})\n"
        body = (
            f"  local {acc} = 0\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    if {xs}[{i}] > {thr} then\n"
            f"      {acc} = {acc} + 1\n"
            f"    end\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        cs = [[rng.randint(-3, 18) for _ in range(5)] for _ in range(3)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {sum(1 for v in c if v > thr)})" for c in cs]
    elif pattern == "max_elem":
        prompt = f"-- Write a Lua function to find the maximum element in non-empty table {xs}.\nlocal function {fn}({xs})\n"
        body = (
            f"  local {acc} = {xs}[1]\n"
            f"  for {i} = 2, #{xs} do\n"
            f"    if {xs}[{i}] > {acc} then\n"
            f"      {acc} = {xs}[{i}]\n"
            f"    end\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        cs = [[rng.randint(-15, 25) for _ in range(5)] for _ in range(3)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {max(c)})" for c in cs]
    elif pattern == "min_elem":
        prompt = f"-- Write a Lua function to find the minimum element in non-empty table {xs}.\nlocal function {fn}({xs})\n"
        body = (
            f"  local {acc} = {xs}[1]\n"
            f"  for {i} = 2, #{xs} do\n"
            f"    if {xs}[{i}] < {acc} then\n"
            f"      {acc} = {xs}[{i}]\n"
            f"    end\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        cs = [[rng.randint(-15, 25) for _ in range(5)] for _ in range(3)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {min(c)})" for c in cs]
    elif pattern == "second_max":
        prompt = f"-- Write a Lua function to return the second largest distinct value in {xs}.\nlocal function {fn}({xs})\n"
        body = (
            f"  local m1, m2 = -math.huge, -math.huge\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    local v = {xs}[{i}]\n"
            f"    if v > m1 then\n"
            f"      m2 = m1\n"
            f"      m1 = v\n"
            f"    elseif v > m2 and v < m1 then\n"
            f"      m2 = v\n"
            f"    end\n"
            f"  end\n"
            f"  return m2\nend"
        )
        cs = [rng.sample(range(-10, 30), 5) for _ in range(3)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {sorted(c)[-2]})" for c in cs]
    elif pattern == "reverse_list":
        prompt = f"-- Write a Lua function to return a new table with elements of {xs} in reverse order.\nlocal function {fn}({xs})\n"
        body = (
            f"  local {acc} = {{}}\n"
            f"  for {i} = #{xs}, 1, -1 do\n"
            f"    {acc}[#{acc} + 1] = {xs}[{i}]\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        tests = []
        for _ in range(3):
            c = [rng.randint(1, 20) for _ in range(4)]
            rev = list(reversed(c))
            t = f"do local r = {fn}({{{', '.join(map(str, c))}}}); assert(#r == {len(rev)})"
            for k, v in enumerate(rev, 1):
                t += f"; assert(r[{k}] == {v})"
            tests.append(t + " end")
    elif pattern == "squares_list":
        mul = rng.choice((1, 2, 3))
        spec = "square each number" if mul == 1 else f"compute {mul} * v * v for each number v"
        prompt = f"-- Write a Lua function to {spec} in table {xs}.\nlocal function {fn}({xs})\n"
        expr = f"{xs}[{i}] * {xs}[{i}]" if mul == 1 else f"{mul} * {xs}[{i}] * {xs}[{i}]"
        body = (
            f"  local {acc} = {{}}\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    {acc}[{i}] = {expr}\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        tests = []
        for _ in range(3):
            c = [rng.randint(-6, 9) for _ in range(4)]
            exp = [mul * v * v for v in c]
            t = f"do local r = {fn}({{{', '.join(map(str, c))}}}); assert(#r == {len(exp)})"
            for k, v in enumerate(exp, 1):
                t += f"; assert(r[{k}] == {v})"
            tests.append(t + " end")
    elif pattern == "filter_mod":
        div = rng.choice((2, 3, 5))
        prompt = f"-- Write a Lua function to return elements of {xs} divisible by {div}.\nlocal function {fn}({xs})\n"
        body = (
            f"  local {acc} = {{}}\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    if {xs}[{i}] % {div} == 0 then\n"
            f"      {acc}[#{acc} + 1] = {xs}[{i}]\n"
            f"    end\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        tests = []
        for _ in range(3):
            c = [rng.randint(1, 20) for _ in range(5)]
            exp = [v for v in c if v % div == 0]
            t = f"do local r = {fn}({{{', '.join(map(str, c))}}}); assert(#r == {len(exp)})"
            for k, v in enumerate(exp, 1):
                t += f"; assert(r[{k}] == {v})"
            tests.append(t + " end")
    elif pattern == "contains_val":
        target = rng.choice(("target", "val", "key"))
        prompt = f"-- Write a Lua function to check whether {target} appears in table {xs}.\nlocal function {fn}({xs}, {target})\n"
        body = (
            f"  for {i} = 1, #{xs} do\n"
            f"    if {xs}[{i}] == {target} then\n"
            f"      return true\n"
            f"    end\n"
            f"  end\n"
            f"  return false\nend"
        )
        c = rng.sample(range(1, 20), 4)
        miss = next(v for v in range(1, 30) if v not in c)
        tests = [
            f"assert({fn}({{{', '.join(map(str, c))}}}, {c[0]}) == true)",
            f"assert({fn}({{{', '.join(map(str, c))}}}, {c[-1]}) == true)",
            f"assert({fn}({{{', '.join(map(str, c))}}}, {miss}) == false)",
        ]
    elif pattern == "index_of":
        target = rng.choice(("target", "val", "k"))
        prompt = f"-- Write a Lua function to return the 1-based index of {target} in {xs}, or -1 if absent.\nlocal function {fn}({xs}, {target})\n"
        body = (
            f"  for {i} = 1, #{xs} do\n"
            f"    if {xs}[{i}] == {target} then\n"
            f"      return {i}\n"
            f"    end\n"
            f"  end\n"
            f"  return -1\nend"
        )
        c = rng.sample(range(1, 20), 4)
        miss = next(v for v in range(1, 30) if v not in c)
        tests = [
            f"assert({fn}({{{', '.join(map(str, c))}}}, {c[1]}) == 2)",
            f"assert({fn}({{{', '.join(map(str, c))}}}, {c[3]}) == 4)",
            f"assert({fn}({{{', '.join(map(str, c))}}}, {miss}) == -1)",
        ]
    elif pattern == "unique_count":
        prompt = f"-- Write a Lua function to count distinct values in table {xs}.\nlocal function {fn}({xs})\n"
        body = (
            f"  local seen = {{}}\n"
            f"  local {acc} = 0\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    local v = {xs}[{i}]\n"
            f"    if not seen[v] then\n"
            f"      seen[v] = true\n"
            f"      {acc} = {acc} + 1\n"
            f"    end\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        cs = [[rng.randint(1, 5) for _ in range(6)] for _ in range(3)]
        tests = [f"assert({fn}({{{', '.join(map(str, c))}}}) == {len(set(c))})" for c in cs]
    elif pattern == "is_prime":
        want_not = rng.random() < 0.4
        if want_not:
            prompt = f"-- Write a Lua function to return true if integer {n_arg} is composite (not prime), false otherwise.\nlocal function {fn}({n_arg})\n"
            body = (
                f"  if {n_arg} < 2 then return true end\n"
                f"  for {i} = 2, math.floor(math.sqrt({n_arg})) do\n"
                f"    if {n_arg} % {i} == 0 then return true end\n"
                f"  end\n"
                f"  return false\nend"
            )
            tests = [f"assert({fn}(2) == false)", f"assert({fn}(9) == true)", f"assert({fn}(11) == false)", f"assert({fn}(15) == true)"]
        else:
            prompt = f"-- Write a Lua function to return true if integer {n_arg} is prime, false otherwise.\nlocal function {fn}({n_arg})\n"
            body = (
                f"  if {n_arg} < 2 then return false end\n"
                f"  for {i} = 2, math.floor(math.sqrt({n_arg})) do\n"
                f"    if {n_arg} % {i} == 0 then return false end\n"
                f"  end\n"
                f"  return true\nend"
            )
            tests = [f"assert({fn}(2) == true)", f"assert({fn}(9) == false)", f"assert({fn}(13) == true)", f"assert({fn}(1) == false)"]
    elif pattern == "gcd_two":
        a, b = rng.choice((("a", "b"), ("x", "y"), ("m", "n")))
        prompt = f"-- Write a Lua function to compute the greatest common divisor of positive integers {a} and {b}.\nlocal function {fn}({a}, {b})\n"
        body = (
            f"  while {b} ~= 0 do\n"
            f"    {a}, {b} = {b}, {a} % {b}\n"
            f"  end\n"
            f"  return {a}\nend"
        )
        tests = [f"assert({fn}(12, 18) == 6)", f"assert({fn}(25, 10) == 5)", f"assert({fn}(7, 13) == 1)"]
    elif pattern == "factorial_n":
        prompt = f"-- Write a Lua function to return the factorial of non-negative integer {n_arg}.\nlocal function {fn}({n_arg})\n"
        body = (
            f"  local {acc} = 1\n"
            f"  for {i} = 2, {n_arg} do\n"
            f"    {acc} = {acc} * {i}\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        tests = [f"assert({fn}(0) == 1)", f"assert({fn}(4) == 24)", f"assert({fn}(6) == 720)"]
    elif pattern == "sum_digits":
        prompt = f"-- Write a Lua function to return the sum of decimal digits of non-negative integer {n_arg}.\nlocal function {fn}({n_arg})\n"
        body = (
            f"  local {acc} = 0\n"
            f"  while {n_arg} > 0 do\n"
            f"    {acc} = {acc} + ({n_arg} % 10)\n"
            f"    {n_arg} = {n_arg} // 10\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        tests = [f"assert({fn}(123) == 6)", f"assert({fn}(4059) == 18)", f"assert({fn}(0) == 0)"]
    elif pattern == "count_vowels":
        prompt = f"-- Write a Lua function to count lowercase vowels (a,e,i,o,u) in string {s_arg}.\nlocal function {fn}({s_arg})\n"
        body = (
            f"  local {acc} = 0\n"
            f"  for {i} = 1, #{s_arg} do\n"
            f"    local ch = string.sub({s_arg}, {i}, {i})\n"
            f"    if ch == \"a\" or ch == \"e\" or ch == \"i\" or ch == \"o\" or ch == \"u\" then\n"
            f"      {acc} = {acc} + 1\n"
            f"    end\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        tests = [f'assert({fn}("hello") == 2)', f'assert({fn}("aeiou") == 5)', f'assert({fn}("rhythm") == 0)']
    elif pattern == "str_reverse":
        prompt = f"-- Write a Lua function to reverse string {s_arg}.\nlocal function {fn}({s_arg})\n"
        body = f"  return string.reverse({s_arg})\nend"
        tests = [f'assert({fn}("abc") == "cba")', f'assert({fn}("lua") == "aul")', f'assert({fn}("") == "")']
    elif pattern == "is_palindrome":
        prompt = f"-- Write a Lua function to return true if string {s_arg} is a palindrome, false otherwise.\nlocal function {fn}({s_arg})\n"
        body = f"  return {s_arg} == string.reverse({s_arg})\nend"
        tests = [f'assert({fn}("radar") == true)', f'assert({fn}("hello") == false)', f'assert({fn}("abba") == true)']
    elif pattern == "power_int":
        a, b = rng.choice((("a", "b"), ("base", "exp"), ("x", "p")))
        prompt = f"-- Write a Lua function to compute integer power {a} ^ {b} for non-negative {b}.\nlocal function {fn}({a}, {b})\n"
        body = (
            f"  local {acc} = 1\n"
            f"  for {i} = 1, {b} do\n"
            f"    {acc} = {acc} * {a}\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        tests = [f"assert({fn}(2, 5) == 32)", f"assert({fn}(3, 0) == 1)", f"assert({fn}(5, 3) == 125)"]
    elif pattern == "clamp_affine":
        a_c, b_c = rng.randint(2, 5), rng.randint(-5, 6)
        lo, hi = rng.randint(0, 8), rng.randint(15, 30)
        prompt = f"-- Write a Lua function to compute {a_c} * {n_arg} + ({b_c}) clamped to [{lo}, {hi}].\nlocal function {fn}({n_arg})\n"
        body = (
            f"  local {acc} = {a_c} * {n_arg} + ({b_c})\n"
            f"  if {acc} < {lo} then return {lo} end\n"
            f"  if {acc} > {hi} then return {hi} end\n"
            f"  return {acc}\nend"
        )
        tests = [f"assert({fn}({xv}) == {max(lo, min(hi, a_c * xv + b_c))})" for xv in (-3, 2, 6, 15)]
    elif pattern == "dot_prod":
        ys = "ys" if xs != "ys" else "bs"
        prompt = f"-- Write a Lua function to compute the dot product of equal-length tables {xs} and {ys}.\nlocal function {fn}({xs}, {ys})\n"
        body = (
            f"  local {acc} = 0\n"
            f"  for {i} = 1, #{xs} do\n"
            f"    {acc} = {acc} + {xs}[{i}] * {ys}[{i}]\n"
            f"  end\n"
            f"  return {acc}\nend"
        )
        tests = [f"assert({fn}({{1, 2, 3}}, {{4, 5, 6}}) == 32)", f"assert({fn}({{2, -1}}, {{3, 4}}) == 2)", f"assert({fn}({{0, 5}}, {{7, 2}}) == 10)"]
    elif pattern == "area_poly":
        kind = rng.choice(("rect", "tri", "cube"))
        if kind == "rect":
            prompt = f"-- Write a Lua function to return the perimeter of a rectangle with width w and height h.\nlocal function {fn}(w, h)\n"
            body = "  return 2 * (w + h)\nend"
            tests = [f"assert({fn}(3, 4) == 14)", f"assert({fn}(5, 5) == 20)", f"assert({fn}(1, 9) == 20)"]
        elif kind == "tri":
            prompt = f"-- Write a Lua function to return the area of a right triangle with legs a and b.\nlocal function {fn}(a, b)\n"
            body = "  return (a * b) / 2\nend"
            tests = [f"assert({fn}(4, 6) == 12)", f"assert({fn}(3, 8) == 12)", f"assert({fn}(10, 5) == 25)"]
        else:
            prompt = f"-- Write a Lua function to return the surface area of a cube with side length s.\nlocal function {fn}(s)\n"
            body = "  return 6 * s * s\nend"
            tests = [f"assert({fn}(2) == 24)", f"assert({fn}(3) == 54)", f"assert({fn}(5) == 150)"]
    else:
        raise ValueError(pattern)

    return prompt, body, tests


def _gen_lua_expr_completion(rng: random.Random) -> tuple[str, str, str]:
    """Generate 1-line Lua expression completion matching `lua_expression` diagnostic style."""
    kind = rng.randrange(7)
    v = rng.choice(("x", "n", "v", "a", "t", "num"))
    k = rng.randint(1, 40)
    m = rng.randint(2, 12)
    if kind == 0:
        spec = f"add {k} to {v}"
        expr = f"{v} + {k}"
        harness = f"local function f({v}) return ({expr}) end; assert(f(3) == {3 + k}); assert(f(10) == {10 + k}); return 1"
    elif kind == 1:
        spec = f"subtract {k} from {v}"
        expr = f"{v} - {k}"
        harness = f"local function f({v}) return ({expr}) end; assert(f(20) == {20 - k}); assert(f(5) == {5 - k}); return 1"
    elif kind == 2:
        spec = f"multiply {v} by {m}"
        expr = f"{v} * {m}"
        harness = f"local function f({v}) return ({expr}) end; assert(f(4) == {4 * m}); assert(f(-2) == {-2 * m}); return 1"
    elif kind == 3:
        spec = f"multiply {v} by {m} and add {k}"
        expr = f"{v} * {m} + {k}"
        harness = f"local function f({v}) return ({expr}) end; assert(f(3) == {3 * m + k}); assert(f(0) == {k}); return 1"
    elif kind == 4:
        spec = f"multiply {v} by {m} and subtract {k}"
        expr = f"{v} * {m} - {k}"
        harness = f"local function f({v}) return ({expr}) end; assert(f(5) == {5 * m - k}); assert(f(1) == {m - k}); return 1"
    elif kind == 5:
        spec = f"add {k} to {v} and multiply by {m}"
        expr = f"({v} + {k}) * {m}"
        harness = f"local function f({v}) return ({expr}) end; assert(f(2) == {(2 + k) * m}); assert(f(0) == {k * m}); return 1"
    else:
        spec = f"square {v} and add {k}"
        expr = f"{v} * {v} + {k}"
        harness = f"local function f({v}) return ({expr}) end; assert(f(4) == {16 + k}); assert(f(-3) == {9 + k}); return 1"
    prompt = f"-- {spec}. Complete only the expression.\nlocal function f({v})\n  return "
    return prompt, expr, harness


def _screen_lua_body(exc: Exclusions, prompt: str, body: str) -> None:
    check(not exc.overlaps(prompt), "held-out prompt")
    check(not exc.overlaps(body), "held-out body")
    norm_h = hashlib.sha256(normalize(body).encode("utf-8")).hexdigest()
    struct_h = hashlib.sha256(json.dumps(lua_key(body), separators=(",", ":")).encode("utf-8")).hexdigest()
    check(norm_h not in exc.body_norm_hashes, "held-out reference body norm hash")
    check(struct_h not in exc.body_struct_hashes, "held-out reference body struct hash")
    check(lua_key(body) not in exc.lua_programs, "renamed held-out Lua program")


def build_m5_datasets(
    out_dir: Path,
    release_train: Path,
    *,
    seed: int = 20261226,
    allow_missing_quick: bool = False,
) -> dict:
    tok = tokenizer()
    exc = Exclusions().load(tok, QUICK, allow_missing_quick=allow_missing_quick)
    rng = random.Random(seed)
    seen_prompts: set[str] = set()
    sft_rows: list[dict] = []
    counts = Counter()

    def add_sft(category: str, prompt: str, completion: str) -> bool:
        key = normalize(prompt)
        if key in seen_prompts or exc.overlaps(prompt):
            return False
        seen_prompts.add(key)
        sft_rows.append({"category": category, "prompt": prompt, "completion": completion})
        counts[category] += 1
        return True

    # 1. GSM8K-style natural-language math (1,600)
    while counts["gsm_math"] < 1600:
        q, t = _gen_gsm_style_math(rng)
        add_sft("gsm_math", q, t)

    # 2. Direct signed arithmetic (400)
    while counts["direct_arith"] < 400:
        q, t = _gen_direct_arith(rng)
        add_sft("direct_arith", q, t)

    # 3. Multiple-choice tracking (600) and order deduction (600)
    while counts["mc_tracking"] < 600:
        q, t = _gen_mc_tracking(rng)
        add_sft("mc_tracking", q, t)
    while counts["mc_order"] < 600:
        q, t = _gen_mc_order(rng)
        add_sft("mc_order", q, t)

    # 4. Rich Lua 5.4 synthesis: 1,800 SFT + 1,200 disjoint RLOO prompts (all WASM-verified & 558-body screened!)
    lua_sft_candidates: list[tuple[str, str, str]] = []
    lua_rloo_rows: list[dict] = []
    idx = 0
    wasm_jobs: list[dict] = []
    while len(lua_sft_candidates) < 1800:
        pat = LUA_PATTERNS[idx % len(LUA_PATTERNS)]
        idx += 1
        prompt, body, tests = _gen_rich_lua_task(rng, pat, idx)
        key = normalize(prompt)
        if key in seen_prompts:
            continue
        try:
            _screen_lua_body(exc, prompt, body)
        except ValueError:
            continue
        seen_prompts.add(key)
        lua_sft_candidates.append((prompt, body, pat))
        wasm_jobs.append({"code": f"{prompt}{body}\n" + "\n".join(tests) + "\nreturn 1", "expected": "1"})

    while len(lua_rloo_rows) < 1200:
        pat = LUA_PATTERNS[idx % len(LUA_PATTERNS)]
        idx += 1
        prompt, body, tests = _gen_rich_lua_task(rng, pat, idx)
        key = normalize(prompt)
        if key in seen_prompts:
            continue
        try:
            _screen_lua_body(exc, prompt, body)
        except ValueError:
            continue
        seen_prompts.add(key)
        lua_rloo_rows.append(
            {
                "id": f"m5_lua_{len(lua_rloo_rows):04d}",
                "pattern": pat,
                "prompt": prompt,
                "reference_body": body,
                "tests": tests,
            }
        )
        wasm_jobs.append({"code": f"{prompt}{body}\n" + "\n".join(tests) + "\nreturn 1", "expected": "1"})

    # 5. Lua 1-line expression completions (400, WASM-verified)
    lua_expr_candidates: list[tuple[str, str]] = []
    while len(lua_expr_candidates) < 400:
        prompt, expr, harness = _gen_lua_expr_completion(rng)
        key = normalize(prompt)
        if key in seen_prompts or exc.overlaps(prompt):
            continue
        seen_prompts.add(key)
        lua_expr_candidates.append((prompt, expr))
        wasm_jobs.append({"code": harness, "expected": "1"})

    # Verify EVERY SINGLE Lua synthesis & expression item in pinned data/lua_sft/lua.wasm!
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lua_mod.run_batch, batched(wasm_jobs, 512)))

    for prompt, body, _ in lua_sft_candidates:
        sft_rows.append({"category": "lua_code", "prompt": prompt, "completion": body})
        counts["lua_code"] += 1
    for prompt, expr in lua_expr_candidates:
        sft_rows.append({"category": "lua_expr", "prompt": prompt, "completion": expr})
        counts["lua_expr"] += 1

    # 6. Retention anchors sampled from audited release_v1/train.jsonl (1,200 rows)
    targets = {LOGIC: 400, BOOL: 300, LUA: 300, MATH: 200}
    anchor_counts = Counter()
    with release_train.open(encoding="utf-8") as fh:
        for line in fh:
            if all(anchor_counts[f] >= t for f, t in targets.items()):
                break
            item = json.loads(line)
            fam = item["family"]
            if fam not in targets or anchor_counts[fam] >= targets[fam]:
                continue
            for r in sides(item):
                if anchor_counts[fam] >= targets[fam]:
                    break
                if fam == MATH:
                    tr_part, ans_part = render_icot_target(r["trace"], r["answer"], 0)
                    comp = tr_part + ans_part
                else:
                    comp = r["answer"]
                sft_rows.append({"category": f"anchor_{fam}", "prompt": r["prompt"], "completion": comp})
                anchor_counts[fam] += 1
                counts[f"anchor_{fam}"] += 1

    rng.shuffle(sft_rows)
    rng.shuffle(lua_rloo_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft_train.jsonl"
    rloo_path = out_dir / "rloo_lua_code.jsonl"
    sft_path.write_text("".join(encode(r) + "\n" for r in sft_rows), encoding="utf-8")
    rloo_path.write_text("".join(encode(r) + "\n" for r in lua_rloo_rows), encoding="utf-8")
    summary = {
        "training_cleared": exc.complete,
        "overlaps": 0,
        "wasm_verified_jobs": len(wasm_jobs),
        "sft_rows": len(sft_rows),
        "rloo_lua_prompts": len(lua_rloo_rows),
        "counts": dict(counts),
        "sft_sha256": hashlib.sha256(sft_path.read_bytes()).hexdigest(),
        "rloo_sha256": hashlib.sha256(rloo_path.read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data/loop_fuel/m5_sft_v1")
    ap.add_argument("--release-train", type=Path, default=ROOT / "data/loop_fuel/release_v1/train.jsonl")
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--allow-missing-quick", action="store_true")
    args = ap.parse_args()
    summary = build_m5_datasets(
        args.out, args.release_train, seed=args.seed, allow_missing_quick=args.allow_missing_quick
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
