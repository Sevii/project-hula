"""Multi-pass evaluation harness for Gecko-50M (5-domain val, PrOntoQA paired eval, pointer/synth EM).

Evaluates any Gecko-50M checkpoint in 1-pass (8 blk), 2-pass (14 blk), and 3-pass (20 blk OOD) modes.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.data import MultiDomainDataLoader
from shared.eval_harness import eval_exact_match_file, greedy_generate
from shared.optim import evaluate_val_losses

_ANSWER_RE = re.compile(r"<answer>(True|False)</answer>")


def _score_prontoqa_completion(key: dict[str, Any], completion_text: str, mode: str) -> tuple[bool, bool]:
    """Return (answer_correct, exact_proof_and_format_valid) matching shared/posttrain/verifiers/prontoqa.py."""
    expected_ans = str(bool(key["answer"]))
    m = _ANSWER_RE.search(completion_text)
    answer_ok = (m is not None) and (m.group(1) == expected_ans)

    proof = ""
    if mode == "reason":
        lines = [key["initial_fact"]]
        for step in key["steps"]:
            lines += [step["rule"], step["derived_fact"]]
        proof = "<think>" + "\n".join(lines) + "</think>"
    expected_full = proof + f"<answer>{expected_ans}</answer>"
    normalized = completion_text.replace("<|eos|>", "").strip()
    exact_ok = normalized == expected_full
    return answer_ok, exact_ok


def eval_prontoqa_split(
    model: Any,
    tokenizer: Tokenizer,
    prompts_path: Path,
    keys_path: Path,
    device: torch.device,
    n_passes: int,
    mode: str = "direct",
    max_pairs: int = 0,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Evaluate counterfactual PrOntoQA pairs in `<|direct|>` or `<|reason|>` mode."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None, "Tokenizer missing <|eos|>"

    keys_by_id = {row["problem_id"]: row for row in (json.loads(l) for l in keys_path.open() if l.strip())}
    prompts = [json.loads(l) for l in prompts_path.open() if l.strip()]

    # Group by pair_id so we compute exact complete-pair accuracy
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pr in prompts:
        key = keys_by_id[pr["problem_id"]]
        by_pair[key["pair_id"]].append({"prompt": pr, "key": key})

    pair_ids = sorted(by_pair.keys())
    if max_pairs > 0:
        pair_ids = pair_ids[:max_pairs]

    mode_marker = "<|direct|>" if mode == "direct" else "<|reason|>"
    tok_cap = 16 if mode == "direct" else max_new_tokens

    by_hops_prompt: dict[int, list[int]] = defaultdict(list)
    by_hops_pair: dict[int, list[int]] = defaultdict(list)
    by_hops_proof: dict[int, list[int]] = defaultdict(list)

    for pid in pair_ids:
        members = by_pair[pid]
        pair_hits = []
        hops = int(members[0]["key"]["hops"])
        for m in members:
            question = m["prompt"]["question"]
            prefix = f"<|bos|><|user|>{question}\n<|assistant|>{mode_marker}"
            prompt_ids = tokenizer.encode(prefix).ids
            gen_ids = greedy_generate(
                model,
                prompt_ids,
                max_new_tokens=tok_cap,
                eos_id=eos_id,
                device=device,
                forward_kwargs={"n_passes": n_passes},
            )
            text = tokenizer.decode(gen_ids, skip_special_tokens=False)
            ans_ok, proof_ok = _score_prontoqa_completion(m["key"], text, mode=mode)
            pair_hits.append(int(ans_ok))
            by_hops_prompt[hops].append(int(ans_ok))
            by_hops_proof[hops].append(int(proof_ok))
        if len(pair_hits) == 2:
            by_hops_pair[hops].append(int(all(pair_hits)))

    all_p = [x for v in by_hops_prompt.values() for x in v]
    all_pair = [x for v in by_hops_pair.values() for x in v]
    all_proof = [x for v in by_hops_proof.values() for x in v]
    return {
        "mode": mode,
        "n_passes": n_passes,
        "n_prompts": len(all_p),
        "n_pairs": len(all_pair),
        "prompt_acc": sum(all_p) / max(1, len(all_p)),
        "pair_acc": sum(all_pair) / max(1, len(all_pair)),
        "proof_valid_rate": sum(all_proof) / max(1, len(all_proof)),
        "by_hops": {
            str(h): {
                "prompt_acc": sum(by_hops_prompt[h]) / max(1, len(by_hops_prompt[h])),
                "pair_acc": sum(by_hops_pair[h]) / max(1, len(by_hops_pair[h])),
                "proof_valid_rate": sum(by_hops_proof[h]) / max(1, len(by_hops_proof[h])),
                "n_pairs": len(by_hops_pair[h]),
            }
            for h in sorted(by_hops_prompt)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gecko-50M across pass counts, domains, and PrOntoQA")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--prontoqa-dir", type=str, default=None)
    parser.add_argument("--synth-eval-dir", type=str, default=None)
    parser.add_argument("--passes", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--max-pairs", type=int, default=100)
    parser.add_argument("--max-synth", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, ckpt = load_model_from_ckpt(args.ckpt, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    use_bf16 = device.type == "cuda"

    results: dict[str, Any] = {
        "ckpt": args.ckpt,
        "arch": getattr(model, "ARCH", "gecko50"),
        "mode": model.cfg.mode,
        "step": ckpt.get("step", 0),
        "tokens_seen": ckpt.get("tokens_seen", 0),
        "by_passes": {},
    }

    val_batches = None
    mix = None
    if args.data_dir:
        mix = {"prose": 35.0 / 64, "code": 13.0 / 64, "lua": 3.0 / 64, "math_synth": 9.0 / 64, "prontoqa": 4.0 / 64}
        present_mix = {d: w for d, w in mix.items() if (Path(args.data_dir) / d / "val" / "manifest.json").exists()}
        val_loader = MultiDomainDataLoader(
            args.data_dir, seq_len=model.cfg.max_seq_len, micro_batch_size=8, global_batch_seqs=64, weights=present_mix, split="val"
        )
        val_batches = {d: val_loader.domain_val_batches(d, num_batches=16, batch_size=8, device=device) for d in present_mix}
        mix = present_mix

    for p in args.passes:
        if model.cfg.mode == "ctrl_nonlooped" and p != 1:
            continue
        p_res: dict[str, Any] = {}
        if val_batches is not None and mix is not None:
            p_res["val"] = evaluate_val_losses(model, val_batches, mix, use_bf16, device.type, forward_kwargs={"n_passes": p})
            print(f"[p={p}] val_loss={p_res['val']['val_loss']:.4f} | " + " ".join(f"{d}={p_res['val'][f'val_loss_{d}']:.4f}" for d in mix))

        if args.prontoqa_dir:
            pq_root = Path(args.prontoqa_dir)
            p_res["prontoqa"] = {}
            for split in ("dev", "test_in_range", "test_depth"):
                pr_p = pq_root / split / "prompts.jsonl"
                ky_p = pq_root / split / "keys.jsonl"
                if pr_p.exists() and ky_p.exists():
                    p_res["prontoqa"][split] = {
                        mode: eval_prontoqa_split(
                            model, tokenizer, pr_p, ky_p, device, n_passes=p, mode=mode, max_pairs=args.max_pairs
                        )
                        for mode in ("direct", "reason")
                    }
                    d_r = p_res["prontoqa"][split]["direct"]
                    r_r = p_res["prontoqa"][split]["reason"]
                    print(
                        f"  [p={p}] PrOntoQA/{split}: "
                        f"direct pair={d_r['pair_acc']*100:.1f}% (prompt={d_r['prompt_acc']*100:.1f}%) | "
                        f"reason pair={r_r['pair_acc']*100:.1f}% (proof={r_r['proof_valid_rate']*100:.1f}%)"
                    )

        if args.synth_eval_dir:
            s_root = Path(args.synth_eval_dir)
            p_res["synth"] = {}
            for fname in ("val_id.jsonl", "val_ood.jsonl", "pointer_grid.jsonl"):
                fp = s_root / fname
                if fp.exists():
                    p_res["synth"][fname] = eval_exact_match_file(
                        model, tokenizer, fp, device, max_examples=args.max_synth, forward_kwargs={"n_passes": p}
                    )
                    print(f"  [p={p}] {fname}: EM={p_res['synth'][fname]['overall_em']*100:.1f}%")

        results["by_passes"][str(p)] = p_res

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved evaluation report to {out_p}")


if __name__ == "__main__":
    main()
