#!/usr/bin/env python3
"""Prepare Stage 2 iCoT (Internalized CoT / Progressive Step-Dropping) datasets for Trapdoor Spider.

Builds verified, compact hop-trace datasets while strictly preserving sealed splits:
  1. PrOntoQA counterfactual pairs from `data/prontoqa/100k_v1/full/`:
       - `prontoqa_train_pairs.jsonl` (from `train.jsonl` ONLY — 50,000 complete twin pairs!)
       - `prontoqa_dev_pairs.jsonl` (from sealed `dev/{prompts,keys}.jsonl`)
       - `prontoqa_test_in_range_pairs.jsonl` (from sealed `test_in_range/{prompts,keys}.jsonl`)
       - `prontoqa_test_depth_pairs.jsonl` (from sealed `test_depth/{prompts,keys}.jsonl`, 4-5 hops OOD!)
  2. Pointer Chasing hop-trace dataset matching `crates/hula-synth/src/main.rs::gen_pointer_chasing`:
       - `pointer_train.jsonl` (hops 2..6, uniform 0..1000 node pool, shuffled edges, zero self-loops)
       - `pointer_val.jsonl` (disjoint prompts, cross-checked against existing hula-synth eval files)

Usage:
  uv run python scripts/prepare_icot_data.py \
      --prontoqa-dir data/prontoqa/100k_v1/full \
      --out-dir ~/Projects/trainingdata/trapdoor24_icot
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def extract_prontoqa_state(fact: str) -> str:
    """Extract compact class/property state from a PrOntoQA fact sentence.

    Examples:
      'Max is a worpus.'  -> 'worpus'
      'Eli is an ompus.'  -> 'ompus'
      'Max is not hot.'   -> 'not hot'
      'Polly is liquid.'  -> 'liquid'
    """
    s = fact.strip()
    if s.endswith("."):
        s = s[:-1].strip()
    marker = " is "
    idx = s.find(marker)
    if idx < 0:
        raise ValueError(f"Cannot parse PrOntoQA fact: {fact!r}")
    pred = s[idx + len(marker) :].strip()
    if pred.startswith("an "):
        pred = pred[3:].strip()
    elif pred.startswith("a "):
        pred = pred[2:].strip()
    if not pred:
        raise ValueError(f"Empty predicate parsed from PrOntoQA fact: {fact!r}")
    return pred


def render_icot_target(trace: list[str], answer: str, drop_steps: int) -> tuple[str, str]:
    """Render `(trace_prefix, answer_suffix)` for a given number of dropped trace steps.

    When `drop_steps >= len(trace)`, `trace_prefix == ""` and `answer_suffix == answer`
    (exact byte-for-byte zero-CoT parity with pretraining and evaluation!).
    """
    d = max(0, min(int(drop_steps), len(trace)))
    rem = trace[d:]
    if not rem:
        return "", answer
    return " " + " -> ".join(rem) + " |", answer


def _build_prontoqa_pair_record(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert two matched twin rows into one lockstep counterfactual pair record."""
    if len(rows) != 2:
        raise ValueError(f"Expected 2 twin rows per pair_id, got {len(rows)}")
    # Deterministic ordering: True twin as 'a', False twin as 'b' (if one of each)
    rows_sorted = sorted(rows, key=lambda r: (0 if r["answer"] else 1, r["problem_id"]))
    if bool(rows_sorted[0]["answer"]) == bool(rows_sorted[1]["answer"]):
        raise ValueError(f"Pair {rows_sorted[0]['pair_id']} does not flip answer!")

    def _pack_side(r: dict[str, Any]) -> dict[str, Any]:
        trace = [extract_prontoqa_state(r["initial_fact"])] + [
            extract_prontoqa_state(st["derived_fact"]) for st in r["steps"]
        ]
        if len(trace) != int(r["hops"]) + 1:
            raise ValueError(f"Trace length mismatch: {len(trace)} != hops+1 ({int(r['hops']) + 1})")
        ans = " True" if bool(r["answer"]) else " False"
        return {
            "problem_id": r["problem_id"],
            "prompt": r["question"].rstrip() + "\nAnswer:",
            "trace": trace,
            "answer": ans,
        }

    return {
        "pair_id": rows_sorted[0]["pair_id"],
        "family_id": rows_sorted[0]["family_id"],
        "hops": int(rows_sorted[0]["hops"]),
        "a": _pack_side(rows_sorted[0]),
        "b": _pack_side(rows_sorted[1]),
    }


def export_prontoqa_split(
    out_path: Path,
    *,
    combined_jsonl: Path | None = None,
    prompts_jsonl: Path | None = None,
    keys_jsonl: Path | None = None,
    max_pairs: int | None = None,
) -> int:
    """Export one PrOntoQA split into lockstep pair JSONL with compact traces."""
    by_pair: dict[str, list[dict[str, Any]]] = {}
    if combined_jsonl is not None:
        with combined_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                by_pair.setdefault(row["pair_id"], []).append(row)
    else:
        assert prompts_jsonl is not None and keys_jsonl is not None
        prompts_map: dict[str, str] = {}
        with prompts_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                prompts_map[row["problem_id"]] = row["question"]
        with keys_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["question"] = prompts_map[row["problem_id"]]
                by_pair.setdefault(row["pair_id"], []).append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pair_ids = sorted(by_pair.keys())
    if max_pairs is not None:
        pair_ids = pair_ids[:max_pairs]

    written = 0
    with out_path.open("w", encoding="utf-8") as out:
        for pid in pair_ids:
            rows = by_pair[pid]
            if len(rows) != 2:
                continue
            rec = _build_prontoqa_pair_record(rows)
            out.write(json.dumps(rec) + "\n")
            written += 1
    return written


def gen_pointer_chasing_with_trace(
    rng: random.Random,
    hops: int,
    target_tokens: int,
) -> dict[str, Any]:
    """Generate one multi-hop pointer-chasing puzzle with exact intermediate hop trace.

    Matches `crates/hula-synth/src/main.rs::gen_pointer_chasing` syntax byte-for-byte:
      prompt: `PTR: n012>n045; ... | START=n012 HOPS=4 =`
      trace:  `["n045", "n789", "n312"]` (length `hops - 1`)
      answer: `" n500"` (leading space matches `--structured` hula-synth & Quick eval!)
    """
    approx_tokens_per_edge = 10
    overhead_tokens = 20
    total_edges = max(hops + 2, (max(0, target_tokens - overhead_tokens) + approx_tokens_per_edge - 1) // approx_tokens_per_edge)
    total_edges = min(998, total_edges)

    active_nodes = rng.sample(range(1000), total_edges)
    chain = active_nodes[: hops + 1]
    edges: list[tuple[int, int]] = [(chain[i], chain[i + 1]) for i in range(hops)]

    # Identical out-degree 1 for terminal node chain[hops]
    tail_next = active_nodes[hops + 1] if total_edges > hops + 1 else chain[0]
    edges.append((chain[hops], tail_next))

    # Distractor edges drawn uniformly from active_nodes with zero self-loops
    n_act = len(active_nodes)
    for src in active_nodes[hops + 1 :]:
        dst = active_nodes[rng.randrange(n_act)]
        if dst == src:
            dst = active_nodes[rng.randrange(1, n_act)]
            if dst == src:
                dst = chain[0]
        edges.append((src, dst))

    rng.shuffle(edges)
    edge_str = "".join(f" n{u:03d}>n{v:03d};" for u, v in edges)
    prompt = f"PTR:{edge_str} | START=n{chain[0]:03d} HOPS={hops} ="
    trace = [f"n{c:03d}" for c in chain[1:hops]]
    answer = f" n{chain[hops]:03d}"
    return {
        "hops": hops,
        "target_tokens": target_tokens,
        "prompt": prompt,
        "trace": trace,
        "answer": answer,
    }


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def export_pointer_chasing(
    out_train: Path,
    out_val: Path,
    *,
    n_train: int = 80_000,
    n_val: int = 500,
    seed: int = 20261225,
    forbidden_eval_files: list[Path] | None = None,
) -> tuple[int, int]:
    """Generate disjoint pointer-chasing train & val JSONL with exact hop traces."""
    forbidden: set[str] = set()
    for fpath in forbidden_eval_files or []:
        if not fpath.exists():
            continue
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                p = row.get("prompt")
                if isinstance(p, str):
                    forbidden.add(_prompt_hash(p))

    rng = random.Random(seed)
    hop_choices = (2, 3, 4, 5, 6)
    tok_choices = (96, 128, 192, 256, 320)

    def _write_split(path: Path, n_target: int) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with path.open("w", encoding="utf-8") as out:
            while written < n_target:
                hops = hop_choices[written % len(hop_choices)]
                ttok = rng.choice(tok_choices)
                rec = gen_pointer_chasing_with_trace(rng, hops=hops, target_tokens=ttok)
                h = _prompt_hash(rec["prompt"])
                if h in forbidden:
                    continue
                forbidden.add(h)
                out.write(json.dumps(rec) + "\n")
                written += 1
        return written

    n_v = _write_split(out_val, n_val)
    n_t = _write_split(out_train, n_train)
    return n_t, n_v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prontoqa-dir", type=Path, default=Path("data/prontoqa/100k_v1/full"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pointer-train", type=int, default=80_000)
    parser.add_argument("--pointer-val", type=int, default=500)
    parser.add_argument("--forbidden-eval", type=Path, nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pq_dir = args.prontoqa_dir
    n_pq_train = export_prontoqa_split(out_dir / "prontoqa_train_pairs.jsonl", combined_jsonl=pq_dir / "train.jsonl")
    n_pq_dev = export_prontoqa_split(
        out_dir / "prontoqa_dev_pairs.jsonl",
        prompts_jsonl=pq_dir / "dev/prompts.jsonl",
        keys_jsonl=pq_dir / "dev/keys.jsonl",
    )
    n_pq_tir = export_prontoqa_split(
        out_dir / "prontoqa_test_in_range_pairs.jsonl",
        prompts_jsonl=pq_dir / "test_in_range/prompts.jsonl",
        keys_jsonl=pq_dir / "test_in_range/keys.jsonl",
    )
    n_pq_td = export_prontoqa_split(
        out_dir / "prontoqa_test_depth_pairs.jsonl",
        prompts_jsonl=pq_dir / "test_depth/prompts.jsonl",
        keys_jsonl=pq_dir / "test_depth/keys.jsonl",
    )

    n_ptr_train, n_ptr_val = export_pointer_chasing(
        out_dir / "pointer_train.jsonl",
        out_dir / "pointer_val.jsonl",
        n_train=args.pointer_train,
        n_val=args.pointer_val,
        seed=args.seed,
        forbidden_eval_files=args.forbidden_eval,
    )

    summary = {
        "prontoqa_train_pairs": n_pq_train,
        "prontoqa_dev_pairs": n_pq_dev,
        "prontoqa_test_in_range_pairs": n_pq_tir,
        "prontoqa_test_depth_pairs": n_pq_td,
        "pointer_train": n_ptr_train,
        "pointer_val": n_ptr_val,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
