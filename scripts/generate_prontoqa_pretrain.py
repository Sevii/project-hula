"""Fast, verifier-checked PrOntoQA direct-answer counterfactual pair generator for Trapdoor pretraining.

Respects ALL family-level exclusion rules of `shared/posttrain/verifiers/prontoqa.py`:
  - Uses the exact same 5-bucket `partition(family_id, hops)` reserving dev (20%) and test_in_range (20%).
  - Enforces a strict pre-generation combinatorial capacity assertion on 1-hop families
    (under the existing 38-noun / 23-property pool, 19,000 1-hop training families exist; default caps
    unique 1-hop pairs at 18,000 and scales total capacity via 2-hop and 3-hop families to 400,000 pairs).
  - Cross-checks zero family/prompt overlap against sealed `data/prontoqa/100k_v1/full/{dev,test_in_range,test_depth}`.
  - Emits plain-text lockstep pair JSONL (`{"pair_id", "hops", "a": {"prompt", "answer"}, "b": ...}`)
    ready for `hula-pack --pack-mode binpack --paired-mode --emit-roles`.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path
from typing import Any

import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.posttrain.verifiers.prontoqa import (
    family_id,
    normalized_prompt,
    partition,
    solve,
)

CONFIG_PATH = ROOT / "data_build/prontoqa_100k.json"
DEFAULT_SEALED_DIR = ROOT / "data/prontoqa/100k_v1/full"

# Exact fictional entity names and single-word properties matching PrOntoQA morphology
ENTITIES: tuple[str, ...] = (
    "Alex", "Fae", "Max", "Polly", "Rex", "Sally", "Sam", "Stella", "Wren",
    "Bram", "Cora", "Dax", "Eli", "Finn", "Gwen", "Hugo", "Iris", "Jude",
    "Kira", "Liam", "Milo", "Nora", "Owen", "Pia", "Quinn", "Rosa", "Toby", "Vera",
)
PROPERTIES: tuple[str, ...] = (
    "aggressive", "amenable", "angry", "bitter", "blue", "bright", "brown", "cold",
    "discordant", "dull", "earthy", "fast", "feisty", "floral", "fruity", "happy",
    "hot", "kind", "large", "liquid", "loud", "luminous", "mean", "melodic",
    "metallic", "moderate", "muffled", "nervous", "opaque", "orange", "overcast",
    "rainy", "red", "shy", "slow", "small", "snowy", "sour", "spicy", "sunny",
    "sweet", "temperate", "transparent", "windy", "wooden",
)


def _article(noun: str) -> str:
    return f"an {noun}" if noun[0] in "aeiou" else f"a {noun}"


def count_unreserved_1hop_capacity(nouns: list[str], props: list[str]) -> dict[str, int]:
    """Exact enumeration of 1-hop family capacity across the 5-bucket family partition."""
    counts = {"train": 0, "dev": 0, "test_in_range": 0}
    n = len(nouns)
    for prop in props:
        for i in range(n):
            ni = nouns[i]
            for j in range(i + 1, n):
                nj = nouns[j]
                fid = family_id(prop, (ni,), (nj,))
                counts[partition(fid, 1)] += 1
    return counts


def _make_pair_questions(
    rng: random.Random,
    hops: int,
    nouns: list[str],
    props: list[str],
    edit_pos: int,
    query_neg: bool,
) -> tuple[str, str, str, bool]:
    """Construct one counterfactual twin pair `(q_true, q_false, fam_id, verified)`."""
    # Need 2 * (hops + 1) distinct class nouns: left[0..hops], right[0..hops]
    # Wait: hops=1 has 1 rule per chain: `left[0] -> prop` and `right[0] -> not prop`!
    # Check verifier convention: for `hops` rules, each path has `hops` classes before terminal property!
    chosen = rng.sample(nouns, 2 * hops)
    left = tuple(chosen[:hops])
    right = tuple(chosen[hops:])
    prop = rng.choice(props)
    fid = family_id(prop, left, right)
    if partition(fid, hops) != "train":
        return "", "", fid, False

    ent_a, ent_b = rng.sample(ENTITIES, 2)
    # Initial sign: left path ends at positive prop, right path ends at negative prop (or flipped)
    left_pos = rng.choice([True, False])

    def render_chain(l_cls: tuple[str, ...], r_cls: tuple[str, ...], l_is_pos: bool) -> list[str]:
        clauses = [
            f"{ent_a} is {_article(l_cls[0])}.",
            f"{ent_b} is {_article(r_cls[0])}.",
        ]
        for k in range(hops - 1):
            clauses.append(f"Every {l_cls[k]} is {_article(l_cls[k + 1])}.")
            clauses.append(f"Every {r_cls[k]} is {_article(r_cls[k + 1])}.")
        l_term = prop if l_is_pos else f"not {prop}"
        r_term = f"not {prop}" if l_is_pos else prop
        clauses.append(f"Every {l_cls[-1]} is {l_term}.")
        clauses.append(f"Every {r_cls[-1]} is {r_term}.")
        return clauses

    # Base graph
    clauses_1 = render_chain(left, right, left_pos)
    # Counterfactual twin swaps the outgoing edge at `edit_pos` between left and right!
    if edit_pos == hops - 1:
        # Swap terminal property sign
        clauses_2 = render_chain(left, right, not left_pos)
    else:
        # Swap class targets at step `edit_pos + 1` onward (exact 2-rule swap, same subjects & word counts)
        l_swap = left[: edit_pos + 1] + right[edit_pos + 1 :]
        r_swap = right[: edit_pos + 1] + left[edit_pos + 1 :]
        # Keep terminal signs attached to original leaf classes so swapping the edge flips ent_a's outcome!
        clauses_2 = [
            f"{ent_a} is {_article(left[0])}.",
            f"{ent_b} is {_article(right[0])}.",
        ]
        for k in range(hops - 1):
            if k == edit_pos:
                clauses_2.append(f"Every {left[k]} is {_article(right[k + 1])}.")
                clauses_2.append(f"Every {right[k]} is {_article(left[k + 1])}.")
            else:
                clauses_2.append(f"Every {left[k]} is {_article(left[k + 1])}.")
                clauses_2.append(f"Every {right[k]} is {_article(right[k + 1])}.")
        l_term = prop if left_pos else f"not {prop}"
        r_term = f"not {prop}" if left_pos else prop
        clauses_2.append(f"Every {left[-1]} is {l_term}.")
        clauses_2.append(f"Every {right[-1]} is {r_term}.")
        _ = (l_swap, r_swap)

    # Apply the exact same random permutation order to both twins
    perm = list(range(len(clauses_1)))
    rng.shuffle(perm)
    ctx_1 = " ".join(clauses_1[i] for i in perm)
    ctx_2 = " ".join(clauses_2[i] for i in perm)

    q_str = f"True or false: {ent_a} is {'not ' if query_neg else ''}{prop}."
    q1 = f"{ctx_1}\n{q_str}"
    q2 = f"{ctx_2}\n{q_str}"

    # Ground-truth answer for ent_a in base graph: True iff (left_pos != query_neg)
    ans1 = left_pos != query_neg
    if ans1:
        return q1, q2, fid, True
    return q2, q1, fid, True


def load_sealed_exclusions(sealed_dir: Path) -> tuple[set[str], set[str]]:
    """Collect all families and normalized prompts from sealed dev/test_in_range/test_depth."""
    sealed_fams: set[str] = set()
    sealed_prompts: set[str] = set()
    if not sealed_dir.exists():
        return sealed_fams, sealed_prompts
    for split in ("dev", "test_in_range", "test_depth"):
        p_path = sealed_dir / split / "prompts.jsonl"
        k_path = sealed_dir / split / "keys.jsonl"
        if p_path.exists():
            with p_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        sealed_prompts.add(normalized_prompt(row["question"]))
        if k_path.exists():
            with k_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        if "family_id" in row:
                            sealed_fams.add(row["family_id"])
    return sealed_fams, sealed_prompts


def generate_pretrain_prontoqa(
    out_dir: Path,
    pairs_by_hop: dict[int, int],
    *,
    seed: int = 20261224,
    sealed_dir: Path = DEFAULT_SEALED_DIR,
    verify_sample: int = 1000,
    reserve_easy: dict[int, int] | None = None,
) -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text())
    pools = config["source"]["concept_pools"]
    nouns = list(pools["fictional_default"]) + list(pools["irrelevant_concept_names"])
    props = list(PROPERTIES)

    # Mandatory pre-generation 1-hop combinatorial capacity assertion (Astra review #1)
    cap_1hop = count_unreserved_1hop_capacity(nouns, props)
    req_1 = pairs_by_hop.get(1, 0)
    if req_1 > cap_1hop["train"]:
        raise ValueError(
            f"Requested {req_1:,} unique 1-hop training pairs exceeds unreserved 1-hop family capacity "
            f"{cap_1hop['train']:,} (total={sum(cap_1hop.values()):,}, dev={cap_1hop['dev']:,}, "
            f"test={cap_1hop['test_in_range']:,}). Cap 1-hop <= {cap_1hop['train']:,} or expand vocab."
        )

    sealed_fams, sealed_prompts = load_sealed_exclusions(sealed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    pairs_by_h_out: dict[int, list[dict[str, Any]]] = {h: [] for h in pairs_by_hop}
    seen_fams_1hop: set[str] = set()
    seen_prompts: set[str] = set()
    verified_count = 0

    for h in sorted(pairs_by_hop.keys()):
        target = pairs_by_hop[h]
        if target <= 0:
            continue
        collected: list[dict[str, Any]] = []
        attempts = 0
        max_attempts = max(100_000, target * 25)
        while len(collected) < target:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(f"Exceeded max_attempts={max_attempts} for hop={h} ({len(collected)}/{target})")
            edit_pos = len(collected) % h
            query_neg = (len(collected) // h) % 2 == 1
            q_true, q_false, fid, ok = _make_pair_questions(rng, h, nouns, props, edit_pos, query_neg)
            if not ok or fid in sealed_fams:
                continue
            if h == 1 and fid in seen_fams_1hop:
                continue
            np_t = normalized_prompt(q_true)
            np_f = normalized_prompt(q_false)
            if np_t in sealed_prompts or np_f in sealed_prompts or np_t in seen_prompts or np_f in seen_prompts:
                continue

            # Independently verify a deterministic subset (or all if small) using shared verifier!
            if verified_count < verify_sample:
                st = solve(q_true)
                sf = solve(q_false)
                assert st.answer is True and sf.answer is False, "Twin answers failed verifier!"
                assert len(st.steps) == h and len(sf.steps) == h, f"Expected {h} hops"
                assert st.family == fid and sf.family == fid
                verified_count += 1

            if h == 1:
                seen_fams_1hop.add(fid)
            seen_prompts.add(np_t)
            seen_prompts.add(np_f)
            collected.append(
                {
                    "pair_id": f"pq_h{h}_{len(collected):06d}",
                    "hops": h,
                    "a": {"prompt": f"{q_true}\nAnswer:", "answer": " True"},
                    "b": {"prompt": f"{q_false}\nAnswer:", "answer": " False"},
                }
            )
        pairs_by_h_out[h] = collected

    # Legacy builds sample easy pairs from full. New builds reserve a disjoint subset.
    all_full: list[dict[str, Any]] = []
    easy_rows: list[dict[str, Any]] = []
    for h in sorted(pairs_by_h_out.keys()):
        rows = pairs_by_h_out[h]
        n = (reserve_easy or {}).get(h, 0)
        if not 0 <= n <= len(rows):
            raise ValueError(f"Invalid easy reserve for hop {h}")
        easy_rows.extend(rows[:n])
        all_full.extend(rows[n:])
    rng.shuffle(all_full)

    def write_zst(path: Path, rows: list[dict[str, Any]]) -> None:
        cctx = zstd.ZstdCompressor(level=3)
        with path.open("wb") as raw_fh, cctx.stream_writer(raw_fh) as zw:
            buf = io.BufferedWriter(zw, buffer_size=1 << 20)
            for r in rows:
                buf.write((json.dumps(r, separators=(",", ":")) + "\n").encode("utf-8"))
            buf.flush()

    write_zst(out_dir / "train_full_pairs.jsonl.zst", all_full)

    # Build train_easy_pairs.jsonl.zst (50% 1-hop / 35% 2-hop / 15% 3-hop for 0-200M warmup ramp)
    n_easy = min(100_000, max(100, len(all_full) // 4))
    easy_ratios = {1: 0.50, 2: 0.35, 3: 0.15} if reserve_easy is None else {}
    for h, ratio in easy_ratios.items():
        pool = pairs_by_h_out.get(h, [])
        if not pool:
            continue
        need = round(n_easy * ratio)
        for k in range(need):
            easy_rows.append(pool[k % len(pool)])
    rng.shuffle(easy_rows)
    write_zst(out_dir / "train_easy_pairs.jsonl.zst", easy_rows)

    # Export sealed dev split as plain-text pairs if present
    dev_pairs_written = 0
    dev_p = sealed_dir / "dev" / "prompts.jsonl"
    dev_k = sealed_dir / "dev" / "keys.jsonl"
    if dev_p.exists() and dev_k.exists():
        p_by_id = {json.loads(l)["problem_id"]: json.loads(l)["question"] for l in dev_p.open() if l.strip()}
        k_rows = [json.loads(l) for l in dev_k.open() if l.strip()]
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for kr in k_rows:
            by_pair.setdefault(kr["pair_id"], []).append(kr)
        with (out_dir / "val_pairs.jsonl").open("w", encoding="utf-8") as fh:
            for pid, items in sorted(by_pair.items()):
                if len(items) != 2:
                    continue
                items.sort(key=lambda r: (0 if str(r["answer"]) == "True" else 1))
                rec = {
                    "pair_id": pid,
                    "hops": items[0]["hops"],
                    "a": {"prompt": f"{p_by_id[items[0]['problem_id']]}\nAnswer:", "answer": f" {items[0]['answer']}"},
                    "b": {"prompt": f"{p_by_id[items[1]['problem_id']]}\nAnswer:", "answer": f" {items[1]['answer']}"},
                }
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                dev_pairs_written += 1

    summary = {
        "seed": seed,
        "one_hop_capacity": cap_1hop,
        "pairs_by_hop": {str(h): len(v) for h, v in pairs_by_h_out.items()},
        "total_unique_pairs": sum(map(len, pairs_by_h_out.values())),
        "total_unique_prompts": len(seen_prompts),
        "train_full_pairs": len(all_full),
        "train_easy_pairs": len(easy_rows),
        "val_pairs_exported": dev_pairs_written,
        "verified_with_solver": verified_count,
        "sealed_families_excluded": len(sealed_fams),
        "sealed_prompts_excluded": len(sealed_prompts),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["smoke", "pretrain_large"], default="pretrain_large")
    parser.add_argument("--pairs-1hop", type=int, default=None)
    parser.add_argument("--pairs-2hop", type=int, default=None)
    parser.add_argument("--pairs-3hop", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--sealed-dir", type=Path, default=DEFAULT_SEALED_DIR)
    parser.add_argument("--verify-sample", type=int, default=1000)
    args = parser.parse_args()

    if args.stage == "smoke":
        by_hop = {1: 50, 2: 100, 3: 100}
    else:
        # 400,000 unique training pairs (~70M unique tokens), respecting 19,000 1-hop ceiling!
        by_hop = {1: 18_000, 2: 150_000, 3: 232_000}

    if args.pairs_1hop is not None:
        by_hop[1] = args.pairs_1hop
    if args.pairs_2hop is not None:
        by_hop[2] = args.pairs_2hop
    if args.pairs_3hop is not None:
        by_hop[3] = args.pairs_3hop

    summary = generate_pretrain_prontoqa(
        args.out_dir,
        by_hop,
        seed=args.seed,
        sealed_dir=args.sealed_dir,
        verify_sample=args.verify_sample,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
