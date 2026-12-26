"""Primitive A: `state_automata` — dyck_counter, perm_s5, and var_tracking with compact traces."""

from __future__ import annotations

import re

from .schema import check, record

AUTOMATA = "state_automata"
TEMPLATES = ("dyck_counter", "perm_s5", "var_tracking")

# S5 generators (adjacent transpositions & 3-cycle)
S5_GENS = {
    "s1": (1, 0, 2, 3, 4),
    "s2": (0, 2, 1, 3, 4),
    "s3": (0, 1, 3, 2, 4),
    "s4": (0, 1, 2, 4, 3),
    "r3": (1, 2, 0, 3, 4),
}
VAR_NAMES = ("a", "b", "c", "d", "x", "y")


def automata_prompts(rng, template_id):
    """Generate a single state_automata prompt (depths 2..6 train; 7..10 reserved OOD)."""
    depth = rng.randint(2, 6)
    if template_id == "dyck_counter":
        # Sequence of `depth` bracket chunks (2-4 parens each) where running depth stays >= 0
        cur = 0
        chunks = []
        for _ in range(depth):
            chunk_len = rng.randint(2, 4)
            chars = []
            for _ in range(chunk_len):
                if cur == 0:
                    ch = "("
                elif cur >= 6:
                    ch = ")"
                else:
                    ch = rng.choice(("(", ")"))
                cur += 1 if ch == "(" else -1
                chars.append(ch)
            chunks.append("".join(chars))
        return f"DYCK: {' '.join(chunks)} | DEPTH ="

    if template_id == "perm_s5":
        start = list("12345")
        rng.shuffle(start)
        gens = [rng.choice(tuple(S5_GENS)) for _ in range(depth)]
        return f"PERM5: {''.join(start)} | {' '.join(gens)} ="

    if template_id == "var_tracking":
        vs = rng.sample(VAR_NAMES, 3)
        inits = [rng.randint(1, 9) for _ in range(3)]
        stmts = [f"{v}={val}" for v, val in zip(vs, inits)]
        for _ in range(depth):
            dst = rng.choice(vs)
            kind = rng.randrange(3)
            if kind == 0:
                stmts.append(f"{dst}={rng.randint(1, 9)}")
            elif kind == 1:
                op = rng.choice(("+", "-"))
                stmts.append(f"{dst}={dst}{op}{rng.randint(1, 5)}")
            else:
                src = rng.choice([v for v in vs if v != dst])
                stmts.append(f"{dst}={dst}+{src}")
        q = rng.choice(vs)
        return f"VARS: {'; '.join(stmts)} | GET {q} ="

    raise ValueError(f"unknown automata template: {template_id}")


def solve_automata(prompt: str):
    """Deterministically replay dyck_counter, perm_s5, or var_tracking."""
    if m := re.fullmatch(r"DYCK: ([() ]+) \| DEPTH =", prompt):
        chunks = m[1].split()
        check(
            2 <= len(chunks) <= 6
            and all(1 <= len(ch) <= 4 and all(c in ("(", ")") for c in ch) for ch in chunks),
            "invalid dyck depth",
        )
        cur = 0
        trace = []
        for i, chunk in enumerate(chunks, 1):
            for c in chunk:
                cur += 1 if c == "(" else -1
                check(cur >= 0, "negative dyck depth")
            trace.append(f"d{i}={cur}")
        return record(AUTOMATA, len(chunks), "dyck_counter", prompt, trace, f" {cur}"), None

    if m := re.fullmatch(r"PERM5: ([1-5]{5}) \| ([a-z0-9 ]+) =", prompt):
        start_s = m[1]
        check(sorted(start_s) == ["1", "2", "3", "4", "5"], "invalid perm5 start")
        gens = m[2].split()
        check(2 <= len(gens) <= 6 and all(g in S5_GENS for g in gens), "invalid perm5")
        state = list(start_s)
        trace = []
        for g in gens:
            perm = S5_GENS[g]
            state = [state[p] for p in perm]
            trace.append("".join(state))
        return record(AUTOMATA, len(gens), "perm_s5", prompt, trace, " " + "".join(state)), None

    if m := re.fullmatch(r"VARS: ([^|]+) \| GET ([a-z]) =", prompt):
        parts = [s.strip() for s in m[1].split(";") if s.strip()]
        check(5 <= len(parts) <= 9, "invalid var_tracking length")
        env: dict[str, int] = {}
        trace = []
        for idx, st in enumerate(parts):
            dst, rhs = st.split("=", 1)
            if idx < 3:
                env[dst] = int(rhs)
                continue
            if re.fullmatch(r"-?\d+", rhs):
                env[dst] = int(rhs)
            elif op_m := re.fullmatch(r"([a-z])([+-])(\d+)", rhs):
                v = env[op_m[1]]
                k = int(op_m[3])
                env[dst] = v + k if op_m[2] == "+" else v - k
            elif var_m := re.fullmatch(r"([a-z])\+([a-z])", rhs):
                env[dst] = env[var_m[1]] + env[var_m[2]]
            else:
                raise ValueError(f"unsupported var stmt: {st!r}")
            trace.append(f"{dst}={env[dst]}")
        depth = len(trace)
        check(2 <= depth <= 6 and m[2] in env, "invalid var_tracking depth/query")
        return record(AUTOMATA, depth, "var_tracking", prompt, trace, f" {env[m[2]]}"), None

    raise ValueError(f"unrecognized automata prompt: {prompt!r}")
