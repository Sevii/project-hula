"""Shared greedy generation, stratified exact-match scoring, and paired edit-sensitivity scoring."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer


@torch.no_grad()
def greedy_generate(
    model: Any,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int,
    device: torch.device,
    forward_kwargs: dict[str, Any] | None = None,
) -> list[int]:
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    kwargs = forward_kwargs or {}
    cache_kwargs: dict[str, Any] = {}
    if "n_passes" in kwargs:
        cache_kwargs["n_passes"] = kwargs["n_passes"]
    cache = model.make_cache(
        batch_size=1,
        max_seq_len=min(model.cfg.max_seq_len, len(prompt_ids) + max_new_tokens + 2),
        dtype=dtype,
        device=device,
        **cache_kwargs,
    )
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits, _, _ = model(x, cache=cache, **kwargs)
    assert logits is not None
    next_id = int(logits[0, -1].argmax().item())
    generated: list[int] = []
    for _ in range(max_new_tokens):
        if next_id == eos_id:
            break
        generated.append(next_id)
        if cache.seq_len >= cache.max_seq_len:
            break
        tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _ = model(tok, cache=cache, **kwargs)
        assert logits is not None
        next_id = int(logits[0, -1].argmax().item())
    return generated


def stratified_sample(rows: list[dict[str, Any]], max_examples: int) -> list[dict[str, Any]]:
    """Sample evenly across task families (or (target_tokens, hops) cells for pointer_grid)."""
    if max_examples <= 0 or len(rows) <= max_examples:
        return rows
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r.get("task"), r.get("target_tokens"), r.get("hops"))
        groups[key].append(r)
    per_group = max(1, max_examples // max(1, len(groups)))
    out: list[dict[str, Any]] = []
    for k in sorted(groups.keys(), key=str):
        out.extend(groups[k][:per_group])
    return out


def eval_exact_match_file(
    model: Any,
    tokenizer: Tokenizer,
    jsonl_path: Path,
    device: torch.device,
    max_examples: int = 0,
    max_new_tokens: int = 24,
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None
    rows = [json.loads(line) for line in jsonl_path.open() if line.strip()]
    rows = stratified_sample(rows, max_examples)

    by_task: dict[str, list[int]] = defaultdict(list)
    grid: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for rec in rows:
        prompt = rec["prompt"]
        expected = rec["answer"].strip()
        prompt_ids = tokenizer.encode(prompt).ids
        if len(prompt_ids) >= model.cfg.max_seq_len - max_new_tokens:
            continue
        gen_ids = greedy_generate(model, prompt_ids, max_new_tokens, eos_id, device, forward_kwargs=forward_kwargs)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        pred_ans = pred.split()[0] if pred.split() else ""
        hit = int(pred_ans == expected)
        by_task[rec["task"]].append(hit)
        if rec.get("target_tokens") is not None and rec.get("hops") is not None:
            grid[str(rec["target_tokens"])][str(rec["hops"])].append(hit)

    all_hits = [h for v in by_task.values() for h in v]
    result: dict[str, Any] = {
        "overall_em": sum(all_hits) / max(1, len(all_hits)),
        "n_examples": len(all_hits),
        "by_task": {k: sum(v) / max(1, len(v)) for k, v in sorted(by_task.items())},
    }
    if grid:
        result["grid"] = {
            tlen: {hops: sum(v) / max(1, len(v)) for hops, v in sorted(hdict.items(), key=lambda kv: int(kv[0]))}
            for tlen, hdict in sorted(grid.items(), key=lambda kv: int(kv[0]))
        }
    return result


def eval_edit_sensitivity_file(
    model: Any,
    tokenizer: Tokenizer,
    jsonl_path: Path,
    device: torch.device,
    max_triples: int = 0,
    max_new_tokens: int = 24,
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate paired (base, relevant_edit, irrelevant_edit) counterfactual consistency triples."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None
    rows = [json.loads(line) for line in jsonl_path.open() if line.strip()]
    if max_triples > 0:
        rows = stratified_sample(rows, max_triples)

    by_task: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"base": [], "relevant": [], "irrelevant": [], "triple_all": [], "flip_correct": []}
    )

    def _run_one(prompt: str, expected: str) -> tuple[str, int] | None:
        prompt_ids = tokenizer.encode(prompt).ids
        if len(prompt_ids) >= model.cfg.max_seq_len - max_new_tokens:
            return None
        gen_ids = greedy_generate(model, prompt_ids, max_new_tokens, eos_id, device, forward_kwargs=forward_kwargs)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        pred_ans = pred.split()[0] if pred.split() else ""
        return pred_ans, int(pred_ans == expected.strip())

    for rec in rows:
        task = rec["task"]
        r_base = _run_one(rec["base_prompt"], rec["base_answer"])
        r_rel = _run_one(rec["relevant_prompt"], rec["relevant_answer"])
        r_irr = _run_one(rec["irrelevant_prompt"], rec["irrelevant_answer"])
        if r_base is None or r_rel is None or r_irr is None:
            continue
        p_base, h_base = r_base
        p_rel, h_rel = r_rel
        p_irr, h_irr = r_irr
        triple_ok = int(h_base and h_rel and h_irr)
        # Model flipped on relevant edit AND stayed stable on irrelevant edit
        flip_ok = int((p_rel != p_base) and (p_irr == p_base))
        b = by_task[task]
        b["base"].append(h_base)
        b["relevant"].append(h_rel)
        b["irrelevant"].append(h_irr)
        b["triple_all"].append(triple_ok)
        b["flip_correct"].append(flip_ok)

    def _mean(xs: list[int]) -> float:
        return sum(xs) / max(1, len(xs))

    summary_by_task = {
        t: {k: _mean(v) for k, v in metrics.items()}
        for t, metrics in sorted(by_task.items())
    }
    all_base = [h for m in by_task.values() for h in m["base"]]
    all_rel = [h for m in by_task.values() for h in m["relevant"]]
    all_irr = [h for m in by_task.values() for h in m["irrelevant"]]
    all_tri = [h for m in by_task.values() for h in m["triple_all"]]
    all_flip = [h for m in by_task.values() for h in m["flip_correct"]]
    return {
        "n_triples": len(all_base),
        "base_em": _mean(all_base),
        "relevant_em": _mean(all_rel),
        "irrelevant_em": _mean(all_irr),
        "triple_all_em": _mean(all_tri),
        "flip_selectivity": _mean(all_flip),
        "by_task": summary_by_task,
    }
