"""Matched live-state multi-binding counterfactual twins generator.

Varies live state L in {1, 2, 4, 8} independently of update count U in {2, 4, 6},
with matched program length (10 initializations + 10 body statements + 1 final query),
overwrites, repeated use after distractors, two independently updated variables
combined in the final operation for all multi-variable groups (L >= 2), randomized
variable names & declaration order, counterfactual twin flips (earlier assignment flip
or dependent update transpose), and held-out syntactic templates + variable names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LIVE_LEVELS = (1, 2, 4, 8)
UPDATE_LEVELS = (2, 4, 6)

# Strictly disjoint variable name pools for train/val_id vs held-out templates
TRAIN_VAR_NAMES = (
    "ax", "bx", "cx", "dx", "ex", "fx", "gx", "hx", "ix", "jx",
    "ka", "kb", "kc", "kd", "ke", "kf", "kg", "kh", "ki", "kj",
    "ma", "mb", "mc", "md", "me", "mf", "mg", "mh", "mi", "mj",
    "pa", "pb", "pc", "pd", "pe", "pf", "pg", "ph", "pi", "pj",
)
HELDOUT_VAR_NAMES = (
    "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8",
    "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8",
    "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8",
)

TRAIN_TEMPLATES = ("lua_local", "imp_set", "bare_eq", "arrow_bind")
HELDOUT_TEMPLATES = ("let_semi", "reg_arrow")


@dataclass(frozen=True)
class Stmt:
    """Single program statement: assign constant, unary-const op, or binary var op."""

    kind: str  # "init", "set_const", "op_const", "op_var"
    dst: str
    a: str | None = None
    op: str | None = None  # "+" or "-"
    b: str | int | None = None
    is_live: bool = True


@dataclass(frozen=True)
class ProgramSpec:
    inits: tuple[Stmt, ...]
    body: tuple[Stmt, ...]
    query_a: str
    query_op: str  # "+" or "-"
    query_b: str | int  # var name for L>=2, small const for L==1


def eval_program(spec: ProgramSpec) -> int:
    env: dict[str, int] = {}
    for st in spec.inits:
        assert st.kind == "init" and isinstance(st.b, int)
        env[st.dst] = st.b
    for st in spec.body:
        if st.kind == "set_const":
            assert isinstance(st.b, int)
            env[st.dst] = st.b
        elif st.kind == "op_const":
            assert st.a is not None and isinstance(st.b, int)
            val = env[st.a]
            env[st.dst] = val + st.b if st.op == "+" else val - st.b
        elif st.kind == "op_var":
            assert st.a is not None and isinstance(st.b, str)
            va, vb = env[st.a], env[st.b]
            env[st.dst] = va + vb if st.op == "+" else va - vb
        else:
            raise ValueError(f"Unknown stmt kind: {st.kind}")
    va = env[spec.query_a]
    vb = env[spec.query_b] if isinstance(spec.query_b, str) else spec.query_b
    return va + vb if spec.query_op == "+" else va - vb


def _render_rhs(st: Stmt) -> str:
    if st.kind in ("init", "set_const"):
        return str(st.b)
    return f"{st.a} {st.op} {st.b}"


def render_program(spec: ProgramSpec, template: str) -> str:
    lines: list[str] = []
    if template == "lua_local":
        for st in spec.inits:
            lines.append(f"local {st.dst} = {st.b}")
        for st in spec.body:
            lines.append(f"{st.dst} = {_render_rhs(st)}")
        lines.append(f"return {spec.query_a} {spec.query_op} {spec.query_b}")
        lines.append("=")
    elif template == "imp_set":
        for st in spec.inits:
            lines.append(f"set {st.dst} = {st.b}")
        for st in spec.body:
            lines.append(f"set {st.dst} = {_render_rhs(st)}")
        lines.append(f"compute {spec.query_a} {spec.query_op} {spec.query_b}")
        lines.append("Answer:")
    elif template == "bare_eq":
        for st in spec.inits:
            lines.append(f"{st.dst} = {st.b}")
        for st in spec.body:
            lines.append(f"{st.dst} = {_render_rhs(st)}")
        lines.append(f"out {spec.query_a} {spec.query_op} {spec.query_b}")
        lines.append("->")
    elif template == "arrow_bind":
        for st in spec.inits:
            lines.append(f"{st.dst} := {st.b}")
        for st in spec.body:
            lines.append(f"{st.dst} := {_render_rhs(st)}")
        lines.append(f"eval {spec.query_a} {spec.query_op} {spec.query_b}")
        lines.append("Output:")
    elif template == "let_semi":
        for st in spec.inits:
            lines.append(f"let {st.dst} = {st.b};")
        for st in spec.body:
            lines.append(f"{st.dst} = {_render_rhs(st)};")
        lines.append(f"result({spec.query_a} {spec.query_op} {spec.query_b}) =>")
    elif template == "reg_arrow":
        for st in spec.inits:
            lines.append(f"reg {st.dst} <- {st.b}")
        for st in spec.body:
            lines.append(f"reg {st.dst} <- {_render_rhs(st)}")
        lines.append(f"query {spec.query_a} {spec.query_op} {spec.query_b}")
        lines.append("Value:")
    else:
        raise ValueError(f"Unknown template: {template}")
    return "\n".join(lines)


def _rand_op(rng: random.Random) -> str:
    return "+" if rng.random() < 0.6 else "-"


def _make_distractor(rng: random.Random, dist_vars: list[str]) -> Stmt:
    d = rng.choice(dist_vars)
    r = rng.random()
    if r < 0.35:
        return Stmt("set_const", d, b=rng.randint(1, 9), is_live=False)
    if r < 0.70 or len(dist_vars) < 2:
        return Stmt("op_const", d, a=d, op=_rand_op(rng), b=rng.randint(1, 5), is_live=False)
    other = rng.choice([v for v in dist_vars if v != d])
    return Stmt("op_var", d, a=d, op=_rand_op(rng), b=other, is_live=False)


def _interleave_with_distractors(
    rng: random.Random,
    live_stmts: list[Stmt],
    dist_vars: list[str],
    total_body: int = 10,
) -> list[Stmt]:
    """Place live statements inside a fixed-length body ensuring distractors appear between uses."""
    n_live = len(live_stmts)
    n_dist = total_body - n_live
    assert n_dist >= 0
    # Spread live indices so there are distractors between updates and before final query when possible
    if n_dist == 0:
        return list(live_stmts)
    # Reserve at least 1 distractor near the end (after last live stmt) for repeated use after distractors
    slots = [False] * total_body
    # Choose n_live positions; leave last slot as distractor with high prob when n_dist >= 1
    avail = list(range(total_body - 1)) if n_dist >= 1 and total_body - 1 >= n_live else list(range(total_body))
    chosen = sorted(rng.sample(avail, n_live))
    for idx in chosen:
        slots[idx] = True
    body: list[Stmt] = []
    li = 0
    for is_l in slots:
        if is_l:
            body.append(live_stmts[li])
            li += 1
        else:
            body.append(_make_distractor(rng, dist_vars))
    return body


def _build_program(rng: random.Random, live_vars: int, updates: int, var_pool: tuple[str, ...]) -> tuple[ProgramSpec, int]:
    """Build a matched program with 10 inits, 10 body stmts, and 1 final query.

    Returns (spec, causal_live_count).
    """
    names = rng.sample(var_pool, 10)
    live = names[:live_vars]
    dist = names[live_vars:]  # >= 2 distractors even for L=8!

    # Randomized initial values in 1..9 and randomized declaration order
    init_vals = {v: rng.randint(1, 9) for v in names}
    decl_order = list(names)
    rng.shuffle(decl_order)
    inits = tuple(Stmt("init", v, b=init_vals[v], is_live=(v in live)) for v in decl_order)

    live_stmts: list[Stmt] = []
    if live_vars == 1:
        a = live[0]
        # Include an overwrite and arithmetic updates on `a`
        if updates == 2:
            live_stmts = [
                Stmt("set_const", a, b=rng.randint(1, 9)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
            ]
        elif updates == 4:
            live_stmts = [
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("set_const", a, b=rng.randint(1, 9)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
            ]
        else:  # updates == 6
            live_stmts = [
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("set_const", a, b=rng.randint(1, 9)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
            ]
        query_a, query_op, query_b = a, _rand_op(rng), rng.randint(1, 5)
        causal_live = 1

    elif live_vars == 2:
        a, b = live
        if updates == 2:
            live_stmts = [
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", b, a=b, op=_rand_op(rng), b=rng.randint(1, 5)),
            ]
        elif updates == 4:
            # Overwrite on one branch + arithmetic updates on both branches
            live_stmts = [
                Stmt("set_const", a, b=rng.randint(1, 9)),
                Stmt("op_const", b, a=b, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", b, a=b, op=_rand_op(rng), b=rng.randint(1, 5)),
            ]
        else:  # updates == 6
            live_stmts = [
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("set_const", b, b=rng.randint(1, 9)),
                Stmt("set_const", a, b=rng.randint(1, 9)),
                Stmt("op_const", b, a=b, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_const", b, a=b, op=_rand_op(rng), b=rng.randint(1, 5)),
            ]
        if rng.random() < 0.5:
            live_stmts = _shuffle_two_independent_branches(rng, live_stmts, {a}, {b})
        query_a, query_op, query_b = a, _rand_op(rng), b
        causal_live = 2

    elif live_vars == 4:
        a, b, c, d = live
        if updates == 2:
            # Both a and b independently updated using c and d -> all 4 causally live!
            live_stmts = [
                Stmt("op_var", a, a=a, op=_rand_op(rng), b=c),
                Stmt("op_var", b, a=b, op=_rand_op(rng), b=d),
            ]
        elif updates == 4:
            # Overwrite/update c & d, then fold into independently updated a & b
            live_stmts = [
                Stmt("op_const", c, a=c, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("set_const", d, b=rng.randint(1, 9)),
                Stmt("op_var", a, a=a, op=_rand_op(rng), b=c),
                Stmt("op_var", b, a=b, op=_rand_op(rng), b=d),
            ]
        else:  # updates == 6
            live_stmts = [
                Stmt("set_const", c, b=rng.randint(1, 9)),
                Stmt("op_const", d, a=d, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_var", a, a=a, op=_rand_op(rng), b=c),
                Stmt("op_var", b, a=b, op=_rand_op(rng), b=d),
                Stmt("op_const", a, a=a, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("op_var", b, a=b, op=_rand_op(rng), b=d),
            ]
        live_stmts = _shuffle_two_independent_branches(rng, live_stmts, {a, c}, {b, d})
        query_a, query_op, query_b = a, _rand_op(rng), b
        causal_live = 4

    elif live_vars == 8:
        a, b, c, d, e, f, g, h = live
        if updates == 2:
            # 2 queried updates (a<-c, b<-d) + 4 active live-state updates on e,f,g,h (all 8 live in state)
            queried = [
                Stmt("op_var", a, a=a, op=_rand_op(rng), b=c),
                Stmt("op_var", b, a=b, op=_rand_op(rng), b=d),
            ]
            extra_live = [
                Stmt("op_var", e, a=e, op=_rand_op(rng), b=g),
                Stmt("op_var", f, a=f, op=_rand_op(rng), b=h),
                Stmt("set_const", g, b=rng.randint(1, 9)),
                Stmt("set_const", h, b=rng.randint(1, 9)),
            ]
            live_stmts = _interleave_preserving_order(rng, queried, extra_live)
            causal_live = 4
        elif updates == 4:
            # 6 causally live (a,c,e and b,d,f) + 2 active live-state updates on g,h
            branch_a = [
                Stmt("op_var", c, a=c, op=_rand_op(rng), b=e),
                Stmt("op_var", a, a=a, op=_rand_op(rng), b=c),
            ]
            branch_b = [
                Stmt("op_var", d, a=d, op=_rand_op(rng), b=f),
                Stmt("op_var", b, a=b, op=_rand_op(rng), b=d),
            ]
            extra_live = [
                Stmt("op_const", g, a=g, op=_rand_op(rng), b=rng.randint(1, 5)),
                Stmt("set_const", h, b=rng.randint(1, 9)),
            ]
            merged = _interleave_preserving_order(rng, branch_a, branch_b)
            live_stmts = _interleave_preserving_order(rng, merged, extra_live)
            causal_live = 6
        else:  # updates == 6 -> ALL 8 causally live in 6 binary updates!
            branch_a = [
                Stmt("op_var", c, a=c, op=_rand_op(rng), b=e),
                Stmt("op_var", a, a=a, op=_rand_op(rng), b=g),
                Stmt("op_var", a, a=a, op=_rand_op(rng), b=c),
            ]
            branch_b = [
                Stmt("op_var", d, a=d, op=_rand_op(rng), b=f),
                Stmt("op_var", b, a=b, op=_rand_op(rng), b=h),
                Stmt("op_var", b, a=b, op=_rand_op(rng), b=d),
            ]
            live_stmts = _interleave_preserving_order(rng, branch_a, branch_b)
            causal_live = 8
        query_a, query_op, query_b = a, _rand_op(rng), b
    else:
        raise ValueError(f"Unsupported live_vars={live_vars}")

    body = _interleave_with_distractors(rng, live_stmts, dist, total_body=10)
    spec = ProgramSpec(inits=inits, body=tuple(body), query_a=query_a, query_op=query_op, query_b=query_b)
    return spec, causal_live


def _interleave_preserving_order(rng: random.Random, seq_a: list[Stmt], seq_b: list[Stmt]) -> list[Stmt]:
    out: list[Stmt] = []
    ia, ib = 0, 0
    while ia < len(seq_a) and ib < len(seq_b):
        if rng.random() < 0.5:
            out.append(seq_a[ia])
            ia += 1
        else:
            out.append(seq_b[ib])
            ib += 1
    out.extend(seq_a[ia:])
    out.extend(seq_b[ib:])
    return out


def _shuffle_two_independent_branches(
    rng: random.Random,
    stmts: list[Stmt],
    branch_a_vars: set[str],
    branch_b_vars: set[str],
) -> list[Stmt]:
    seq_a = [s for s in stmts if s.dst in branch_a_vars]
    seq_b = [s for s in stmts if s.dst in branch_b_vars]
    return _interleave_preserving_order(rng, seq_a, seq_b)


def _make_counterfactual_twin(
    rng: random.Random,
    spec: ProgramSpec,
    base_ans: int,
    prefer_transpose: bool,
) -> tuple[ProgramSpec, str] | None:
    """Create a counterfactual twin by transposing two dependent updates OR flipping one earlier assignment."""
    # Try dependent update transpose first when requested
    if prefer_transpose:
        body = list(spec.body)
        candidates: list[tuple[int, int]] = []
        for i in range(len(body)):
            if not body[i].is_live:
                continue
            for j in range(i + 1, len(body)):
                if not body[j].is_live:
                    continue
                si, sj = body[i], body[j]
                # Dependent if one writes what the other reads or both write same var
                writes_i = si.dst
                reads_i = {x for x in (si.a, si.b) if isinstance(x, str)}
                writes_j = sj.dst
                reads_j = {x for x in (sj.a, sj.b) if isinstance(x, str)}
                if writes_i == writes_j or writes_i in reads_j or writes_j in reads_i:
                    candidates.append((i, j))
        rng.shuffle(candidates)
        for i, j in candidates:
            new_body = list(body)
            new_body[i], new_body[j] = new_body[j], new_body[i]
            cand = ProgramSpec(spec.inits, tuple(new_body), spec.query_a, spec.query_op, spec.query_b)
            if eval_program(cand) != base_ans:
                return cand, "transpose"

    # Otherwise (or fallback), flip one earlier live initial assignment or live overwrite!
    inits = list(spec.inits)
    init_indices = [i for i, st in enumerate(inits) if st.is_live]
    rng.shuffle(init_indices)
    for idx in init_indices:
        old = inits[idx]
        assert isinstance(old.b, int)
        deltas = [d for d in (-3, -2, -1, 1, 2, 3) if 1 <= old.b + d <= 9]
        rng.shuffle(deltas)
        for delta in deltas:
            new_inits = list(inits)
            new_inits[idx] = Stmt("init", old.dst, b=old.b + delta, is_live=True)
            cand = ProgramSpec(tuple(new_inits), spec.body, spec.query_a, spec.query_op, spec.query_b)
            if eval_program(cand) != base_ans:
                return cand, "assign_flip"

    # Also try flipping a live set_const overwrite in body (for L=1 where init may be overwritten!)
    body = list(spec.body)
    ow_indices = [i for i, st in enumerate(body) if st.is_live and st.kind == "set_const"]
    rng.shuffle(ow_indices)
    for idx in ow_indices:
        old = body[idx]
        assert isinstance(old.b, int)
        deltas = [d for d in (-3, -2, -1, 1, 2, 3) if 1 <= old.b + d <= 9]
        rng.shuffle(deltas)
        for delta in deltas:
            new_body = list(body)
            new_body[idx] = Stmt("set_const", old.dst, b=old.b + delta, is_live=True)
            cand = ProgramSpec(spec.inits, tuple(new_body), spec.query_a, spec.query_op, spec.query_b)
            if eval_program(cand) != base_ans:
                return cand, "overwrite_flip"
    return None


def generate_split(
    *,
    split_name: str,
    pairs_per_cell: int,
    templates: tuple[str, ...],
    var_pool: tuple[str, ...],
    seed: int,
    seen_prompts: set[str],
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    pair_idx = 0

    for live_vars in LIVE_LEVELS:
        for updates in UPDATE_LEVELS:
            made = 0
            attempts = 0
            while made < pairs_per_cell:
                attempts += 1
                if attempts > pairs_per_cell * 40:
                    raise RuntimeError(f"Failed to generate enough unique pairs for L={live_vars}, U={updates}")
                spec_a, causal_live = _build_program(rng, live_vars, updates, var_pool)
                ans_a = eval_program(spec_a)
                prefer_transpose = (made % 2 == 1)
                twin = _make_counterfactual_twin(rng, spec_a, ans_a, prefer_transpose=prefer_transpose)
                if twin is None:
                    continue
                spec_b, flip_kind = twin
                ans_b = eval_program(spec_b)
                if ans_a == ans_b:
                    continue
                tmpl = templates[(made + live_vars + updates) % len(templates)]
                prompt_a = render_program(spec_a, tmpl)
                prompt_b = render_program(spec_b, tmpl)
                if prompt_a in seen_prompts or prompt_b in seen_prompts or prompt_a == prompt_b:
                    continue
                seen_prompts.add(prompt_a)
                seen_prompts.add(prompt_b)

                gid = f"{split_name}_L{live_vars}_U{updates}_p{pair_idx:05d}"
                pair_idx += 1
                made += 1
                for arm_tag, prompt, ans in (("a", prompt_a, ans_a), ("b", prompt_b, ans_b)):
                    rows.append(
                        {
                            "id": f"{gid}_{arm_tag}",
                            "pair_id": gid,
                            "twin_side": arm_tag,
                            "split": split_name,
                            "live_vars": live_vars,
                            "causal_live_vars": causal_live,
                            "updates": updates,
                            "template": tmpl,
                            "flip_kind": flip_kind,
                            "prompt": prompt,
                            "answer": str(ans),
                        }
                    )
    return rows


_STRICT_INT_RE = re.compile(r"^\s*(-?\d+)\s*$")


def grade_prediction(raw_text: str, gold_answer: str) -> dict[str, bool]:
    """Strict integer answer grading + format validity."""
    m = _STRICT_INT_RE.match(raw_text)
    valid = m is not None
    strict_ok = valid and (int(m.group(1)) == int(gold_answer))
    return {"valid": valid, "strict_ok": strict_ok}


def generate_dataset(out_dir: Path, *, train_pairs_per_cell: int = 500, val_pairs_per_cell: int = 20, test_pairs_per_cell: int = 40, seed: int = 1729) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    train_rows = generate_split(
        split_name="train",
        pairs_per_cell=train_pairs_per_cell,
        templates=TRAIN_TEMPLATES,
        var_pool=TRAIN_VAR_NAMES,
        seed=seed,
        seen_prompts=seen,
    )
    val_rows = generate_split(
        split_name="val_id",
        pairs_per_cell=val_pairs_per_cell,
        templates=TRAIN_TEMPLATES,
        var_pool=TRAIN_VAR_NAMES,
        seed=seed + 101,
        seen_prompts=seen,
    )
    test_rows = generate_split(
        split_name="test_heldout",
        pairs_per_cell=test_pairs_per_cell,
        templates=HELDOUT_TEMPLATES,
        var_pool=HELDOUT_VAR_NAMES,
        seed=seed + 202,
        seen_prompts=seen,
    )

    def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> str:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    meta: dict[str, Any] = {
        "seed": seed,
        "live_levels": list(LIVE_LEVELS),
        "update_levels": list(UPDATE_LEVELS),
        "train_templates": list(TRAIN_TEMPLATES),
        "heldout_templates": list(HELDOUT_TEMPLATES),
        "splits": {},
    }
    for name, items in (("train", train_rows), ("val_id", val_rows), ("test_heldout", test_rows)):
        p = out_dir / f"{name}.jsonl"
        sha = _write_jsonl(p, items)
        by_l = {str(lv): sum(1 for r in items if r["live_vars"] == lv) // 2 for lv in LIVE_LEVELS}
        flip_counts: dict[str, int] = {}
        for r in items:
            if r["twin_side"] == "a":
                flip_counts[r["flip_kind"]] = flip_counts.get(r["flip_kind"], 0) + 1
        meta["splits"][name] = {
            "rows": len(items),
            "pairs": len(items) // 2,
            "sha256": sha,
            "pairs_by_live_vars": by_l,
            "flip_kinds": flip_counts,
            "mean_prompt_chars": round(sum(len(r["prompt"]) for r in items) / max(1, len(items)), 1),
        }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/loop_fuel/live_state_twins_v1"))
    ap.add_argument("--train-pairs-per-cell", type=int, default=500)
    ap.add_argument("--val-pairs-per-cell", type=int, default=20)
    ap.add_argument("--test-pairs-per-cell", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1729)
    args = ap.parse_args()
    meta = generate_dataset(
        args.out_dir,
        train_pairs_per_cell=args.train_pairs_per_cell,
        val_pairs_per_cell=args.val_pairs_per_cell,
        test_pairs_per_cell=args.test_pairs_per_cell,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
