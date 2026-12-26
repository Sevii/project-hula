"""Shared batched KV-cached decoding, `<think>` stripping, and `maj@k` / `pass@k` voting helpers."""

from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any, Callable

import torch
import torch.nn.functional as F

from shared.evaluation.scoring import stop_at
from shared.model_api import evaluation_kwargs, final_hidden

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)


def strip_think(text: str) -> str:
    """Strip completed `<think>...</think>` blocks for final-answer grading.

    If a `<think>` tag was opened without a closing `</think>`, returns the text
    after the last `<think>` (or original text if empty) as a best-effort fallback.
    """
    if not text:
        return text
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if cleaned and not _THINK_OPEN_RE.search(cleaned):
        return cleaned
    if "</think>" in text.lower():
        idx = text.lower().rfind("</think>")
        return text[idx + len("</think>") :].strip()
    return _THINK_OPEN_RE.sub("", text).strip()


def _sample_next_tokens(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample next token IDs `[B]` from `[B, V]` logits using temperature + top-p nucleus."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)

    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove_mask = cumprobs > float(top_p)
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        filtered_probs = F.softmax(sorted_logits, dim=-1)
        sampled_pos = torch.multinomial(filtered_probs, num_samples=1, generator=generator)
        return sorted_indices.gather(-1, sampled_pos).squeeze(-1)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


@torch.inference_mode()
def decode_batch(
    model: Any,
    tok: Any,
    ids: list[int],
    kind: str,
    device: torch.device,
    *,
    n_samples: int = 1,
    cap: int = 256,
    stops: list[str] | None = None,
    inference: dict[str, Any] | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 1729,
) -> list[dict[str, Any]]:
    """Generate `n_samples` completions for a single prompt in one batched KV-cached pass.

    When `temperature == 0.0` (greedy), `n_samples=1` matches `shared.evaluation.scoring.decode`.
    """
    if not ids or cap < 1 or len(ids) + cap > model.cfg.max_seq_len:
        raise ValueError(f"Prompt ({len(ids)}) + cap ({cap}) exceeds max_seq_len ({model.cfg.max_seq_len})")

    bsz = int(n_samples)
    eos = tok.token_to_id("<|eos|>")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    settings = evaluation_kwargs(model) if inference is None else dict(inference)
    cache = model.make_cache(batch_size=bsz, max_seq_len=len(ids) + cap, dtype=dtype, device=device, **settings)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    x = torch.tensor([ids] * bsz, dtype=torch.long, device=device)
    emitted: list[list[int]] = [[] for _ in range(bsz)]
    raws: list[str] = [""] * bsz
    reasons: list[str] = ["limit"] * bsz
    done: list[bool] = [False] * bsz

    start = time.perf_counter()
    prefilled = start

    for step in range(cap):
        hidden, _ = final_hidden(model, x, cache=cache, **settings)
        logits = F.linear(hidden[:, -1], model.tok_emb.weight)
        next_ids = _sample_next_tokens(logits, temperature=temperature, top_p=top_p, generator=gen)
        if step == 0:
            prefilled = time.perf_counter()

        next_list = next_ids.tolist()
        for b in range(bsz):
            if done[b]:
                continue
            tid = int(next_list[b])
            emitted[b].append(tid)
            if eos is not None and tid == eos:
                reasons[b] = "eos"
                done[b] = True
                continue
            raw_b = tok.decode(emitted[b], skip_special_tokens=False)
            raws[b] = raw_b
            st = stop_at(kind, raw_b, stops)
            if st is not None:
                reasons[b] = st[1]
                done[b] = True

        if all(done):
            break
        x = next_ids.unsqueeze(-1)

    end = time.perf_counter()
    prefill_s = prefilled - start
    decode_s = end - prefilled

    results: list[dict[str, Any]] = []
    for b in range(bsz):
        raw_b = raws[b]
        st = stop_at(kind, raw_b, stops)
        completion = st[0] if st is not None else raw_b
        results.append(
            {
                "raw": raw_b,
                "completion": completion,
                "stop": reasons[b],
                "token_ids": emitted[b],
                "new_tokens": len(emitted[b]),
                "prefill_s": prefill_s,
                "decode_s": decode_s,
            }
        )
    return results


def majority_vote(
    predictions: list[str | None],
    *,
    k: int | None = None,
    canonicalize: Callable[[str], str] | None = None,
) -> str | None:
    """Return the most common non-None prediction among the first `k` samples (ties -> first seen)."""
    subset = predictions[:k] if k is not None else predictions
    valid: list[tuple[str, str]] = []
    for p in subset:
        if p is None:
            continue
        key = canonicalize(p) if canonicalize is not None else p
        valid.append((key, p))
    if not valid:
        return None
    counts = Counter(k for k, _ in valid)
    best_count = max(counts.values())
    for key, orig in valid:
        if counts[key] == best_count:
            return orig
    return None


def summarize_voting(
    sample_outcomes: list[dict[str, Any]],
    *,
    is_equivalent: Callable[[str, str], bool] | None = None,
    target: str | None = None,
    ks: tuple[int, ...] = (4, 8),
) -> dict[str, Any]:
    """Compute `maj@k` and `pass@k` from a list of per-sample grade dicts (`correct`, `prediction`)."""
    n = len(sample_outcomes)
    preds = [o.get("prediction") for o in sample_outcomes]
    corrects = [bool(o.get("correct")) for o in sample_outcomes]
    valid_rate = sum(1 for p in preds if p is not None) / max(1, n)

    out: dict[str, Any] = {
        "n_samples": n,
        "sample_valid_rate": valid_rate,
    }
    for k in ks:
        if n < k:
            continue
        out[f"pass_at_{k}"] = int(any(corrects[:k]))
        maj_pred = majority_vote(preds, k=k)
        if maj_pred is None:
            maj_ok = 0
        elif target is not None and is_equivalent is not None:
            maj_ok = int(is_equivalent(maj_pred, target))
        else:
            # Match against any sample with identical prediction string
            maj_ok = int(any(p == maj_pred and c for p, c in zip(preds[:k], corrects[:k], strict=True)))
        out[f"maj_at_{k}"] = maj_ok
        out[f"maj_at_{k}_pred"] = maj_pred
    return out
