"""Evaluation suite for Trapdoor Spider (`trapdoor24`):
  - Multi-depth Burrow sweep (`R_burrow in {0, 4, 8, 12, 16, 20, 24, 28}`)
  - PrOntoQA counterfactual COMPLETE-PAIR accuracy (1-3 hop ID & sealed 4-5 hop OOD!)
  - `lua_exec` direct execution exact match (`val_id` D1-D3 & `test_ood` D4!)
  - Zero-training kill-switches: `collapse_lanes`, `freeze_burrow1_routing`, asymmetric parity check!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.trapdoor24.model import Trapdoor24Transformer
from shared.data import MultiDomainDataLoader
from shared.evaluation.lua_exec import check_lua_exec
from shared.optim import evaluate_val_losses


@torch.no_grad()
def eval_prontoqa_pairs(
    model: Trapdoor24Transformer,
    tokenizer: Tokenizer,
    pairs_jsonl: Path,
    *,
    r_burrow: int,
    max_pairs: int = 200,
    device: torch.device,
) -> dict[str, Any]:
    """Score complete-pair accuracy using asymmetric Trapdoor decoding (zero CoT!)."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    rows = [json.loads(l) for l in pairs_jsonl.open("r", encoding="utf-8") if l.strip()][:max_pairs]
    n_pairs = 0
    both_ok = 0
    single_ok = 0
    by_hop: dict[int, list[int]] = {}

    for row in rows:
        n_pairs += 1
        hop = int(row.get("hops", 0))
        pair_hits = 0
        for side in ("a", "b"):
            prompt = row[side]["prompt"]
            expected = row[side]["answer"].strip()
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            gen = model.generate_asymmetric(inp, max_new_tokens=6, r_burrow_answer=r_burrow, eos_id=eos_id)
            pred = tokenizer.decode(gen[0].tolist(), skip_special_tokens=True).strip().split()
            got = pred[0] if pred else ""
            if got == expected:
                single_ok += 1
                pair_hits += 1
        ok_pair = int(pair_hits == 2)
        both_ok += ok_pair
        by_hop.setdefault(hop, []).append(ok_pair)

    return {
        "n_pairs": n_pairs,
        "paired_acc": both_ok / max(1, n_pairs),
        "single_acc": single_ok / max(1, 2 * n_pairs),
        "paired_acc_by_hop": {str(h): sum(v) / max(1, len(v)) for h, v in sorted(by_hop.items())},
    }


@torch.no_grad()
def eval_lua_exec(
    model: Trapdoor24Transformer,
    tokenizer: Tokenizer,
    eval_jsonl: Path,
    *,
    r_burrow: int,
    max_items: int = 200,
    device: torch.device,
) -> dict[str, Any]:
    """Score exact direct output match on procedural Lua 5.4 snippets (zero CoT!), stratified by family."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("Lua execution scoring requires an EOS token")
    all_rows = [json.loads(l) for l in eval_jsonl.open("r", encoding="utf-8") if l.strip()]
    if max_items > 0 and len(all_rows) > max_items:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in all_rows:
            grouped.setdefault(str(row.get("family", "all")), []).append(row)
        fam_keys = sorted(grouped.keys())
        rows: list[dict[str, Any]] = []
        idx = 0
        while len(rows) < max_items:
            added = False
            for k in fam_keys:
                bucket = grouped[k]
                if idx < len(bucket):
                    rows.append(bucket[idx])
                    added = True
                    if len(rows) >= max_items:
                        break
            if not added:
                break
            idx += 1
    else:
        rows = all_rows

    hits = 0
    first_line_hits = 0
    depth_hits: list[int] = []
    by_fam: dict[str, list[int]] = {}
    for row in rows:
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate_asymmetric(inp, max_new_tokens=12, r_burrow_answer=r_burrow, eos_id=eos_id)
        tokens = gen[0].tolist()
        eos_hit = bool(tokens and tokens[-1] == eos_id)
        raw = tokenizer.decode(tokens[:-1] if eos_hit else tokens, skip_special_tokens=False)
        ok = int(check_lua_exec(row["answer"], raw, eos_hit) == "exact_match")
        hits += ok
        first_line_hits += int(raw.partition("\n")[0].strip() == row["answer"].strip())
        family = str(row.get("family", "all"))
        by_fam.setdefault(family, []).append(ok)
        # Legacy built-ins used nominal depths, and some D4 function rows had only 8 ops.
        if (row.get("bucket") == "D4" and 9 <= row.get("ops", 0) <= 14
                and (family != "lua_builtins" or row.get("depth_version") == 2)):
            depth_hits.append(ok)
    return {
        "n_items": len(rows),
        "grading_version": "lua-exec-strict-v2",
        "first_line_accuracy": first_line_hits / max(1, len(rows)),
        "d4_depth_items": len(depth_hits),
        "d4_depth_exact_match": sum(depth_hits) / len(depth_hits) if depth_hits else None,
        "exact_match": hits / max(1, len(rows)),
        "by_family": {f: sum(v) / max(1, len(v)) for f, v in sorted(by_fam.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--prontoqa-pairs", type=Path, default=None)
    parser.add_argument("--lua-exec-id", type=Path, default=None)
    parser.add_argument("--lua-exec-ood", type=Path, default=None)
    parser.add_argument("--burrow-sweep", type=str, default="0,4,8,12,16,24")
    parser.add_argument("--max-em", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=12)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_ckpt(args.ckpt, device)
    assert isinstance(model, Trapdoor24Transformer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    sweep = [int(x) for x in args.burrow_sweep.split(",") if x.strip()]

    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "burrow_sweep": {},
        "kill_switches": {},
    }

    if args.data_dir is not None:
        from models.trapdoor24.train import _resolve_val_weights

        tcfg = ckpt.get("train_config", {})
        weights = tcfg.get("domain_weights", {"prose": 0.5, "prontoqa": 0.5})
        present = _resolve_val_weights(args.data_dir, weights, seq_len=model.cfg.max_seq_len, prefer_binpack=True)
        val_loader = MultiDomainDataLoader(
            args.data_dir, seq_len=model.cfg.max_seq_len, micro_batch_size=2, global_batch_seqs=4,
            weights=present, split="val", prefer_binpack=True,
        )
        val_batches = {
            d: val_loader.domain_val_batches_masked(d, num_batches=args.val_batches, batch_size=2, device=device)
            for d in present
        }
        for rb in sweep:
            v = evaluate_val_losses(
                model, val_batches, present, device.type == "cuda", device.type, {"r_burrow": rb, "use_flex_mask": False}
            )
            report["burrow_sweep"].setdefault(str(rb), {})["val"] = v

        rb_p = model.cfg.default_eval_burrow
        for ks_name, kw in [
            ("collapse_lanes", {"r_burrow": rb_p, "collapse_lanes": True, "use_flex_mask": False}),
            ("freeze_burrow1_routing", {"r_burrow": rb_p, "freeze_burrow1_routing": True, "use_flex_mask": False}),
        ]:
            report["kill_switches"][ks_name] = evaluate_val_losses(
                model, val_batches, present, device.type == "cuda", device.type, kw
            )

    for rb in sweep:
        slot = report["burrow_sweep"].setdefault(str(rb), {})
        if args.prontoqa_pairs and args.prontoqa_pairs.exists():
            slot["prontoqa_pairs"] = eval_prontoqa_pairs(
                model, tokenizer, args.prontoqa_pairs, r_burrow=rb, max_pairs=args.max_em, device=device
            )
        if args.lua_exec_id and args.lua_exec_id.exists():
            slot["lua_exec_id"] = eval_lua_exec(
                model, tokenizer, args.lua_exec_id, r_burrow=rb, max_items=args.max_em, device=device
            )
        if args.lua_exec_ood and args.lua_exec_ood.exists():
            slot["lua_exec_ood"] = eval_lua_exec(
                model, tokenizer, args.lua_exec_ood, r_burrow=rb, max_items=args.max_em, device=device
            )

    out_str = json.dumps(report, indent=2)
    print(out_str)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_str)


if __name__ == "__main__":
    main()
