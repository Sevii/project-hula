"""Verified state transitions, nested LIFO scopes & DFS backtracking (`state_transitions`) for `nextgen_1b_v1`.

Four deterministic sub-families verified by exact Python simulation:
  1. Register swaps & conditional mutations (non-commutative state composition — exercises Cuttlefish/Chameleon)
  2. Nested lexical scope push/pop frames (outer variable preservation across shadowed inner blocks — exercises Nautilus)
  3. Explicit stack machine (`PUSH`, `POP`, `SWAP`, `ADD`, `SUB`, `DUP`) execution
  4. Tree/grid DFS dead-end backtrack traces (pop back to open fork and report remaining branch — exercises Nautilus/Termite)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

_TRAIN_VARS = ("a", "b", "c", "d", "e", "f")
_VAL_VARS = ("p", "q", "r", "s", "t", "u")


def _vars_for(split: str) -> tuple[str, ...]:
    return _VAL_VARS if split == "val" else _TRAIN_VARS


def _make_register_swaps(rng: random.Random, split: str) -> dict[str, str]:
    names = list(_vars_for(split)[: rng.randint(4, 6)])
    state = {k: rng.randint(1, 25) for k in names}
    lines = ["Init: " + ", ".join(f"{k}={state[k]}" for k in names)]
    n_ops = rng.randint(5, 10)
    for step in range(1, n_ops + 1):
        op = rng.choice(("swap", "add", "sub", "cond_swap", "set"))
        x, y = rng.sample(names, 2)
        if op == "swap":
            state[x], state[y] = state[y], state[x]
            lines.append(f"{step}. swap({x}, {y})")
        elif op == "add":
            delta = rng.randint(1, 9)
            state[x] += delta
            lines.append(f"{step}. {x} = {x} + {delta}")
        elif op == "sub":
            delta = rng.randint(1, 7)
            state[x] -= delta
            lines.append(f"{step}. {x} = {x} - {delta}")
        elif op == "cond_swap":
            if state[x] > state[y]:
                state[x], state[y] = state[y], state[x]
            lines.append(f"{step}. if {x} > {y}: swap({x}, {y})")
        else:
            state[x] = state[y] + rng.randint(-3, 4)
            diff = state[x] - state[y]
            sign = f"+ {diff}" if diff >= 0 else f"- {-diff}"
            lines.append(f"{step}. {x} = {y} {sign}")

    target = rng.choice(names)
    prompt = "State trace:\n" + "\n".join(lines) + f"\nFinal value of {target}: "
    return {"prompt": prompt, "answer": str(state[target]), "family": "state_swaps"}


def _make_nested_scopes(rng: random.Random, split: str) -> dict[str, str]:
    names = list(_vars_for(split)[:4])
    outer = {k: rng.randint(1, 20) for k in names}
    stack: list[dict[str, int]] = [dict(outer)]
    lines = ["global: " + ", ".join(f"{k}={outer[k]}" for k in names)]

    def emit_block(depth: int) -> None:
        indent = "  " * depth
        n_stmts = rng.randint(2, 3)
        for _ in range(n_stmts):
            choice = rng.random()
            if depth < 3 and choice < 0.35:
                lines.append(f"{indent}enter_scope {{")
                stack.append({})
                emit_block(depth + 1)
                stack.pop()
                lines.append(f"{indent}}}")
            elif choice < 0.70:
                v = rng.choice(names)
                val = rng.randint(1, 30)
                stack[-1][v] = val
                lines.append(f"{indent}local {v} = {val}")
            else:
                v = rng.choice(names)
                delta = rng.randint(-5, 9)
                # Mutate nearest enclosing binding
                for frame in reversed(stack):
                    if v in frame:
                        frame[v] += delta
                        break
                sign = f"+ {delta}" if delta >= 0 else f"- {-delta}"
                lines.append(f"{indent}{v} = {v} {sign}")

    # Guarantee at least one nested enter_scope so LIFO frame preservation is always tested
    lines.append("enter_scope {")
    stack.append({})
    emit_block(1)
    stack.pop()
    lines.append("}")
    if rng.random() < 0.5:
        v = rng.choice(names)
        d = rng.randint(1, 6)
        stack[0][v] += d
        lines.append(f"{v} = {v} + {d}")

    q_var = rng.choice(names)
    prompt = "Lexical scope trace:\n" + "\n".join(lines) + f"\nAfter all scopes exit, value of {q_var}: "
    return {"prompt": prompt, "answer": str(stack[0][q_var]), "family": "state_scopes"}


def _make_stack_machine(rng: random.Random, split: str) -> dict[str, str]:
    lo, hi = (31, 65) if split == "val" else (1, 28)
    st: list[int] = [rng.randint(lo, hi), rng.randint(lo, hi)]
    lines = [f"PUSH {st[0]}", f"PUSH {st[1]}"]
    n_ops = rng.randint(5, 10)
    for _ in range(n_ops):
        ops = ["PUSH", "DUP"]
        if len(st) >= 2:
            ops.extend(["SWAP", "ADD", "SUB", "POP"])
        op = rng.choice(ops)
        if op == "PUSH":
            v = rng.randint(lo, hi)
            st.append(v)
            lines.append(f"PUSH {v}")
        elif op == "DUP":
            st.append(st[-1])
            lines.append("DUP")
        elif op == "POP":
            st.pop()
            lines.append("POP")
        elif op == "SWAP":
            st[-1], st[-2] = st[-2], st[-1]
            lines.append("SWAP")
        elif op == "ADD":
            b, a = st.pop(), st.pop()
            st.append(a + b)
            lines.append("ADD")
        elif op == "SUB":
            b, a = st.pop(), st.pop()
            st.append(a - b)
            lines.append("SUB")
    ans = st[-1] if st else "EMPTY"
    prompt = "Stack machine (top is rightmost; SUB computes second - top):\n" + "\n".join(lines) + "\nTop of stack: "
    return {"prompt": prompt, "answer": str(ans), "family": "state_stack"}


def _make_dfs_backtrack(rng: random.Random, split: str) -> dict[str, str]:
    letters = ("P", "Q", "R", "S", "V", "W", "X", "Z") if split == "val" else ("A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "M", "N")
    n_forks = rng.randint(3, 7)
    # Draw distinct randomized node labels so millions of unique backtrack traces exist with 0 train/val overlap
    used_labels: set[str] = set()

    def next_node() -> str:
        while True:
            lbl = f"{rng.choice(letters)}{rng.randint(1, 99)}"
            if lbl not in used_labels:
                used_labels.add(lbl)
                return lbl

    fork_stack: list[tuple[str, list[str]]] = []
    lines: list[str] = []
    root = next_node()

    # Root fork with 2..4 branches
    branches = [next_node() for _ in range(rng.choice((2, 3, 4)))]
    lines.append(f"At {root}: open branches [{', '.join(branches)}]. Take {branches[0]}.")
    fork_stack.append((root, branches[1:]))
    cur = branches[0]

    for _ in range(n_forks):
        if rng.random() < 0.58:
            # Fork further (2 or 3 branches)
            sub = [next_node() for _ in range(rng.choice((2, 2, 3)))]
            lines.append(f"At {cur}: open branches [{', '.join(sub)}]. Take {sub[0]}.")
            fork_stack.append((cur, sub[1:]))
            cur = sub[0]
        else:
            # Dead end -> backtrack to nearest open fork
            lines.append(f"At {cur}: dead end. Backtrack to nearest fork with an unvisited branch.")
            while fork_stack and not fork_stack[-1][1]:
                fork_stack.pop()
            if not fork_stack:
                break
            fork_node, rem = fork_stack[-1]
            nxt = rem.pop(0)
            lines.append(f"Returned to {fork_node}; take next open branch {nxt}.")
            cur = nxt

    lines.append(f"At {cur}: dead end. Backtrack to nearest fork with an unvisited branch.")
    while fork_stack and not fork_stack[-1][1]:
        fork_stack.pop()
    if fork_stack:
        fork_node, rem = fork_stack[-1]
        ans = f"{fork_node} -> {rem[0]}"
    else:
        ans = "DONE"
    prompt = "DFS exploration trace:\n" + "\n".join(lines) + "\nNext fork and branch (or DONE): "
    return {"prompt": prompt, "answer": ans, "family": "state_dfs"}


def generate_state_transitions(
    out_path: Path,
    *,
    num_examples: int,
    split: str = "train",
    seed: int = 20261231,
    exclusions: Any = None,
) -> dict[str, Any]:
    """Generate `num_examples` deduplicated, deterministically simulated state-transition tasks."""
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    makers = (_make_register_swaps, _make_nested_scopes, _make_stack_machine, _make_dfs_backtrack)
    seen: set[bytes] = set()
    counts = {k: 0 for k in ("state_swaps", "state_scopes", "state_stack", "state_dfs")}
    kept = skipped = 0

    with out_path.open("w", encoding="utf-8") as fh:
        while kept < num_examples:
            row = makers[kept % len(makers)](rng, split)
            h = hashlib.sha256(row["prompt"].encode()).digest()
            if h in seen:
                skipped += 1
                continue
            if exclusions is not None and exclusions.overlaps(row["prompt"]):
                skipped += 1
                continue
            seen.add(h)
            counts[row["family"]] += 1
            fh.write(json.dumps({"prompt": row["prompt"], "answer": row["answer"]}, ensure_ascii=False) + "\n")
            kept += 1

    return {"out": str(out_path), "split": split, "examples": kept, "skipped": skipped, "families": counts}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-examples", type=int, default=2000)
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--seed", type=int, default=20261231)
    args = p.parse_args(argv)
    print(json.dumps(generate_state_transitions(args.out, num_examples=args.num_examples, split=args.split, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
