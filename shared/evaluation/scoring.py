"""Free-running generation and separate, reference-conditioned diagnostics (model-agnostic)."""

from __future__ import annotations

import re
import time

import torch
import torch.nn.functional as F

from shared.model_api import evaluation_kwargs, final_hidden, supports_kwarg

from .manifest import CAP, continuation_ids, prompt_ids
from .sandbox import grade


def stop_at(kind, text, stops=None):
    """Return the usable completion and stop reason when a delimiter has arrived."""
    if stops is not None:
        hits = [(text.index(s), s) for s in stops if s in text]
        if hits:
            pos, stop = min(hits)
            return text[:pos], stop
        return None
    if kind == "lambada":
        match = re.match(r"\s*(\S+)\s", text)
        if match:
            return match[1], "word"
    if kind in ("code", "expression", "gym", "babi") and "\n" in text:
        return text[: text.index("\n") + 1], "newline"
    if kind == "body":
        match = re.search(r"(?m)^\S", text)
        if match:
            return text[: match.start()], "dedent"
    return None


def _call_forward_hidden(model, x, cache=None, override=None, inference=None):
    """Dispatch architecture-specific override cleanly to `model.forward_hidden`."""
    kwargs = evaluation_kwargs(model) if inference is None else dict(inference)
    if override is not None:
        arch = getattr(model, "ARCH", "loop30")
        kwargs["eval_override" if arch == "probeloop50" else "gate_override"] = override
    return final_hidden(model, x, cache=cache, **kwargs)


def decode(model, tok, ids, kind, device, override=None, *, cap=None, stops=None, inference=None):
    """The only inputs are the prefix, the task stop policy and model settings."""
    cap = CAP[kind] if cap is None else cap
    if not ids or cap < 1 or len(ids) + cap > model.cfg.max_seq_len:
        raise ValueError("Prompt and generation budget do not fit")
    eos = tok.token_to_id("<|eos|>")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    settings = evaluation_kwargs(model) if inference is None else inference
    cache = model.make_cache(batch_size=1, max_seq_len=len(ids) + cap, dtype=dtype, device=device, **settings)
    x = torch.tensor([ids], device=device)
    emitted = []
    raw = ""
    reason = "limit"
    start = time.perf_counter()
    for step in range(cap):
        hidden, _ = _call_forward_hidden(model, x, cache=cache, override=override, inference=settings)
        scores = (
            model.project_logits(hidden[:, -1])
            if hasattr(model, "project_logits")
            else F.linear(hidden[:, -1], model.tok_emb.weight)
        )
        index = int(scores.argmax().item())
        if step == 0:
            prefilled = time.perf_counter()
        emitted.append(index)
        if index == eos:
            reason = "eos"
            break
        raw = tok.decode(emitted, skip_special_tokens=False)
        stop = stop_at(kind, raw, stops)
        if stop:
            reason = stop[1]
            break
        x = torch.tensor([[index]], device=device)
    end = time.perf_counter()
    completion = (stop_at(kind, raw, stops) or (raw, reason))[0]
    return {
        "raw": raw,
        "completion": completion,
        "stop": reason,
        "token_ids": emitted,
        "new_tokens": len(emitted),
        "prefill_s": prefilled - start,
        "decode_s": end - prefilled,
    }


def nll(model, ids, target, device, override=None, *, inference=None):
    """Sum causal NLL on the continuation only. No accuracy uses these logits."""
    if not ids or not target:
        raise ValueError("Empty context or continuation")
    if len(ids) + len(target) - 1 > model.cfg.max_seq_len:
        raise ValueError("Prompt and continuation do not fit")
    x = torch.tensor([ids + target[:-1]], device=device)
    inf_kw = evaluation_kwargs(model) if inference is None else dict(inference)
    if supports_kwarg(model.forward_hidden, "prompt_end") and "prompt_end" not in inf_kw:
        inf_kw["prompt_end"] = len(ids) - 1
    hidden, _ = _call_forward_hidden(model, x, override=override, inference=inf_kw)
    logits = (
        model.project_logits(hidden[0, len(ids) - 1 :])
        if hasattr(model, "project_logits")
        else F.linear(hidden[0, len(ids) - 1 :], model.tok_emb.weight)
    )
    return F.cross_entropy(logits.float(), torch.tensor(target, device=device), reduction="sum").item()


def judge(kind, pred, target, group):
    if pred["stop"] == "limit":
        return 0
    text = pred["completion"]
    if kind == "code":
        return int(text == target)
    if "/spell_backward/" in group:
        return int(text.strip().casefold() == target.casefold())
    return int(text.strip() == target)


def evaluate_item(model, tok, item, device, image=None, condition="normal_learned", means=None, mid=False):
    group = item["group"]
    kind = group.split("/")[0]
    started = time.perf_counter()
    out = {"group": group, "id": item["id"], "condition": condition, "stratum": item["stratum"]}
    if kind == "loss":
        block = torch.tensor([item["ids"]], device=device)
        _, loss, _ = model(block[:, :-1], targets=block[:, 1:], **evaluation_kwargs(model))
        return dict(out, loss=loss.item(), elapsed_s=time.perf_counter() - started)

    def encode(s):
        return tok.encode(s).ids

    def override():
        if condition == "normal_learned":
            return None
        if condition in ("p2_shuffle", "scramble_s"):
            gen = torch.Generator(device=device).manual_seed(int(item["id"][:15], 16))
            return {"mode": condition, "prompt_length": len(ids), "generator": gen}
        return {"mode": condition, "values": means}

    ids = prompt_ids(tok, item)
    out["length"] = len(ids)
    if kind in ("blimp", "hellaswag"):
        scores = [-nll(model, ids, continuation_ids(tok, kind, choice), device) for choice in item["choices"]]
        norm = [s / len(c) for s, c in zip(scores, item["choices"], strict=True)]
        out.update(scores=scores, accuracy=int(scores.index(max(scores)) == item["gold"]))
        if kind == "hellaswag":
            out["acc_norm"] = int(norm.index(max(norm)) == item["gold"])
    else:
        pred = decode(model, tok, ids, kind, device, override())
        out.update(pred)
        if kind in ("body", "expression"):
            out.update(grade(item, pred["completion"], pred["stop"] != "limit", image))
        elif kind == "prose":
            tokens = encode(pred["raw"])
            grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
            out.update(
                repetition=(1 - len(set(grams)) / len(grams)) if grams else 0.0,
                early_stop=int(len(tokens) < 16),
            )
        else:
            target = item["target"]
            out["accuracy"] = judge(kind, pred, target, group)
            if kind == "babi":
                blind = decode(model, tok, encode(item["blind"]), kind, device)
                base = judge(kind, blind, target, group)
                out.update(blind=blind, blind_accuracy=base, story_gain=out["accuracy"] - base)
            if kind == "edit":
                for name in ("other", "control"):
                    variant = item[name]
                    generation = decode(model, tok, prompt_ids(tok, variant), kind, device)
                    generation["accuracy"] = judge(kind, generation, variant["target"], group)
                    out[name] = generation
                both = out["accuracy"] * out["other"]["accuracy"]
                out.update(
                    both=both,
                    all_three=both * out["control"]["accuracy"],
                    flip=int(pred["completion"].strip() != out["control"]["completion"].strip()),
                )
            if group.startswith("gym/letter_counting"):
                out["always_one"] = int(target == "1")
            t = time.perf_counter()
            suffix = continuation_ids(tok, kind, target)
            score = nll(model, ids, suffix, device, override())
            out.update(target_nll=score, target_tokens=len(suffix), target_bytes=len(target.encode()))
            if mid and kind == "lambada" and len(ids) > 32:
                out["context_gain"] = nll(model, ids[-32:], suffix, device) - score
            out["diagnostic_s"] = time.perf_counter() - t
    return dict(out, elapsed_s=time.perf_counter() - started)
