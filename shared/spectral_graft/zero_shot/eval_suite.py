"""Universal 4-tier Step-0 (zero-gradient-step) evaluation suite for the Hula model zoo.

Works seamlessly across all Project Hula model architectures:
  - Loop30 (1-pass & 2-pass)
  - Shrew-16M (R >= 1)
  - ProbeLoop-50M (warmstart & multi-round)
  - Chameleon-38M (L = 0..18 + cheb_mode controls)
  - Mantis-Raptor / Mantis-Turbo / Trapdoor-24M / Kestrel-25M / Firefly-27M / Nautilus-24M / Cuttlefish-31M
  - Gemma-48M (passes = 1..4)

Evaluation tiers (strictly zero gradient steps, zero data leakage):
  Tier 1: Unseen Prose+Lua BPB, Reserved BPB, Held-out Anchor BPB/PPL, Scratch-Token Equivalence,
          plus fit-only Empirical 1-gram and 2-gram baselines.
  Tier 2: Next-token Top-1 / Top-5 / Top-20 accuracy (Prose & Lua separately) and a deterministic
          Synthetic In-Context Copy / Induction Battery ([A B ... A -> B] across lags 4, 16, 64, 128).
  Tier 3: Paired PrOntoQA log-prob accuracy (588 balanced pairs), Contrastive Lua answer log-prob
          (600 pairs) + optional greedy lua600, and a fixed 5-prompt raw generation gallery.
  Tier 4: Depth-scaling curves, mechanism ablations, SpineCos, eff_rank, and exact param verification.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from shared.spectral_graft import prontoqa, recipient_eval
from shared.spectral_graft.cohorts import bits_per_byte
from shared.spectral_graft.stage0_loop30 import Stage0Layout

# Fixed 5-prompt raw generation gallery covering prose, technical text, Lua, loop tracing, and in-context copy.
GENERATION_GALLERY_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "prose_narrative",
        "The lighthouse keeper climbed the iron stairs before dusk, checking the brass lamp and the storm shutters. "
        "Below the cliff, the tide",
    ),
    (
        "prose_technical",
        "In a relational database, an index improves query latency by keeping keys sorted in pages rather than "
        "scanning every row. When a table",
    ),
    (
        "lua_function",
        "local function sum_even(xs)\n  local total = 0\n  for i = 1, #xs do\n    if xs[i] % 2 == 0 then\n",
    ),
    (
        "lua_trace",
        "local a = {3, 5, 2, 4}\nlocal x = 1\nfor i = 1, 3 do\n  x = a[x]\nend\nprint(x)\n-- output:\n",
    ),
    (
        "in_context_copy",
        "Records:\nalpha -> 73\nbeta -> 19\ngamma -> 42\ndelta -> 88\nLookup:\nbeta -> 19\ndelta -> 88\ngamma ->",
    ),
)


def _filter_forward_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only keyword arguments accepted by `fn` (unless `fn` accepts **kwargs)."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    valid = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in valid}


def get_final_norm_module(model: nn.Module) -> nn.Module | None:
    """Locate the final normalization layer before LM readout across all Hula architectures."""
    for attr in ("final_norm", "readout_norm"):
        mod = getattr(model, attr, None)
        if mod is not None:
            return mod
    base = getattr(model, "base", None)
    if base is not None:
        mod = getattr(base, "final_norm", None)
        if mod is not None:
            return mod
    return None


def get_tok_emb(model: nn.Module) -> nn.Embedding:
    """Locate the tied token embedding table across all Hula architectures."""
    emb = getattr(model, "tok_emb", None)
    if emb is not None:
        return emb
    base = getattr(model, "base", None)
    if base is not None and getattr(base, "tok_emb", None) is not None:
        return base.tok_emb
    raise AttributeError(f"Could not find tok_emb on {type(model).__name__}")


def model_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    forward_kwargs: dict[str, Any] | None = None,
    intra_doc_mask: bool = False,
) -> torch.Tensor:
    """Compute `[B, T, V]` FP32 logits uniformly for any Hula architecture."""
    arch = getattr(model, "ARCH", "")
    fk = dict(forward_kwargs or {})
    if arch == "loop30":
        cfg = getattr(model, "cfg", None)
        if cfg is not None and getattr(cfg, "mode", "one_pass") == "two_pass_gated":
            fk["intra_doc_mask"] = False
            fk["use_flex_mask"] = False
        else:
            fk.setdefault("intra_doc_mask", intra_doc_mask)
            fk.setdefault("use_flex_mask", False)
    elif arch in ("gemma48", "trapdoor24", "kestrel25", "mantis_turbo", "mantis50", "mantis_raptor", "chameleon38", "firefly27", "nautilus24", "cuttlefish31", "weaver29"):
        fk.setdefault("intra_doc_mask", intra_doc_mask)
        fk.setdefault("use_flex_mask", False)

    call_kw = _filter_forward_kwargs(model.forward, fk)
    out = model(input_ids, **call_kw)
    if isinstance(out, tuple):
        logits = out[0]
    else:
        logits = out
    assert logits is not None, f"Model {arch} returned None logits"
    return logits


def _extract_doc_sequences(cohort: dict[str, Any], eos_id: int = 1, pad_id: int = 2) -> list[tuple[list[int], int]]:
    """Extract individual `(ids, n_scored_targets)` documents from a packed BPB cohort."""
    tokens = cohort["tokens"]
    mask = cohort["mask"]
    docs: list[tuple[list[int], int]] = []
    for row_ids, row_mask in zip(tokens, mask, strict=True):
        ids_np = row_ids.cpu().numpy()
        m_np = row_mask.cpu().numpy()
        t_len = len(ids_np)
        i = 0
        while i < t_len:
            if ids_np[i] == pad_id:
                break
            j = i
            while j < t_len and ids_np[j] != eos_id and ids_np[j] != pad_id:
                j += 1
            if j > i + 1 and m_np[i + 1 : j].any():
                scored_count = int(m_np[i + 1 : j].sum())
                docs.append((ids_np[i:j].tolist(), scored_count))
            i = j + 1
    return docs


@torch.no_grad()
def score_cohort_universal(
    model: nn.Module,
    cohort: dict[str, Any],
    *,
    forward_kwargs: dict[str, Any] | None = None,
    batch_size: int = 2,
    domain_counts: dict[str, tuple[int, int]] | None = None,
    primary_domains: tuple[str, ...] = ("prose", "lua_starcoder"),
) -> dict[str, Any]:
    """Score any Hula model on a packed BPB cohort with exact per-doc BPB and Top-1/5/20 accuracy.

    Automatically uses doc-isolated evaluation for architectures that do not support `intra_doc_mask=True`
    (such as `Loop30` two-pass, `ProbeLoop-50M`, and `Shrew-16M`), and packed masked evaluation otherwise.
    """
    device = next(model.parameters()).device
    arch = getattr(model, "ARCH", "")
    cfg = getattr(model, "cfg", None)
    eos_id = int(getattr(cfg, "eos_id", 1))
    pad_id = int(getattr(cfg, "pad_id", 2))
    needs_doc_isolated = (
        arch in ("probeloop50", "shrew16")
        or (arch == "loop30" and getattr(cfg, "mode", "one_pass") == "two_pass_gated")
    )

    was_training = model.training
    model.eval()
    doc_bits: list[float] = []
    doc_top1: list[int] = []
    doc_top5: list[int] = []
    doc_top20: list[int] = []
    doc_toks: list[int] = []
    total_nll = 0.0

    try:
        if needs_doc_isolated:
            docs = _extract_doc_sequences(cohort, eos_id=eos_id, pad_id=pad_id)
            for ids, scored_count in docs:
                t_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                t_tgt = torch.tensor(ids[1:], dtype=torch.long, device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg = model_logits(model, t_in, forward_kwargs=forward_kwargs, intra_doc_mask=False)[0].float()
                sl = slice(0, scored_count)
                lg_s = lg[sl]
                y_s = t_tgt[sl]
                losses = F.cross_entropy(lg_s, y_s, reduction="none").double()
                s_nll = float(losses.sum().item())
                total_nll += s_nll
                doc_bits.append(s_nll / math.log(2.0))
                top20 = lg_s.topk(20, dim=-1).indices
                hits = top20 == y_s.unsqueeze(-1)
                doc_top1.append(int(hits[:, 0].sum().item()))
                doc_top5.append(int(hits[:, :5].any(dim=-1).sum().item()))
                doc_top20.append(int(hits.any(dim=-1).sum().item()))
                doc_toks.append(int(len(y_s)))
        else:
            x_all, mask_all = cohort["tokens"], cohort["mask"]
            for ids, eligible in zip(x_all.split(batch_size), mask_all.split(batch_size), strict=True):
                ids = ids.to(device)
                valid = eligible[:, 1:].to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg_full = model_logits(model, ids[:, :-1], forward_kwargs=forward_kwargs, intra_doc_mask=True)
                lg_v = lg_full[valid].float()
                y_v = ids[:, 1:][valid]
                losses = F.cross_entropy(lg_v, y_v, reduction="none").double()
                total_nll += float(losses.sum().item())
                top20 = lg_v.topk(20, dim=-1).indices
                hits = top20 == y_v.unsqueeze(-1)
                t1_v = hits[:, 0].cpu()
                t5_v = hits[:, :5].any(dim=-1).cpu()
                t20_v = hits.any(dim=-1).cpu()

                # Split flat masked positions back into individual documents.
                lengths: list[int] = []
                for row in eligible.cpu():
                    padded = torch.cat((torch.tensor([False]), row, torch.tensor([False])))
                    starts = torch.nonzero(padded[1:] & ~padded[:-1], as_tuple=False).flatten()
                    ends = torch.nonzero(~padded[1:] & padded[:-1], as_tuple=False).flatten()
                    lengths.extend((ends - starts).tolist())

                losses_cpu = losses.cpu()
                for part_l, p1, p5, p20 in zip(
                    losses_cpu.split(lengths),
                    t1_v.split(lengths),
                    t5_v.split(lengths),
                    t20_v.split(lengths),
                    strict=True,
                ):
                    doc_bits.append(float(part_l.sum().item()) / math.log(2.0))
                    doc_top1.append(int(p1.sum().item()))
                    doc_top5.append(int(p5.sum().item()))
                    doc_top20.append(int(p20.sum().item()))
                    doc_toks.append(int(len(part_l)))
    finally:
        model.train(was_training)

    nbytes = int(cohort["bytes"])
    overall_bpb = total_nll / (math.log(2.0) * max(1, nbytes))
    tot_tok = max(1, sum(doc_toks))
    result: dict[str, Any] = {
        "overall_bpb": round(overall_bpb, 5),
        "overall_top1": round(sum(doc_top1) / tot_tok, 5),
        "overall_top5": round(sum(doc_top5) / tot_tok, 5),
        "overall_top20": round(sum(doc_top20) / tot_tok, 5),
        "total_tokens": sum(doc_toks),
        "n_docs": len(doc_bits),
    }

    if domain_counts is not None and len(doc_bits) == sum(n for n, _ in domain_counts.values()):
        docs_by_dom: dict[str, list[float]] = {}
        dom_bpb: dict[str, float] = {}
        dom_acc: dict[str, dict[str, float]] = {}
        cur = 0
        for dom, (n_d, d_bytes) in domain_counts.items():
            sl = slice(cur, cur + n_d)
            docs_by_dom[dom] = doc_bits[sl]
            dom_bpb[dom] = round(sum(doc_bits[sl]) / max(1, d_bytes), 5)
            dtok = max(1, sum(doc_toks[sl]))
            dom_acc[dom] = {
                "top1": round(sum(doc_top1[sl]) / dtok, 5),
                "top5": round(sum(doc_top5[sl]) / dtok, 5),
                "top20": round(sum(doc_top20[sl]) / dtok, 5),
                "tokens": sum(doc_toks[sl]),
            }
            cur += n_d

        prim_bits = sum(sum(docs_by_dom[d]) for d in primary_domains)
        prim_bytes = sum(domain_counts[d][1] for d in primary_domains)
        prim_toks = max(1, sum(dom_acc[d]["tokens"] for d in primary_domains))
        prim_t1 = sum(round(dom_acc[d]["top1"] * dom_acc[d]["tokens"]) for d in primary_domains)
        prim_t5 = sum(round(dom_acc[d]["top5"] * dom_acc[d]["tokens"]) for d in primary_domains)
        prim_t20 = sum(round(dom_acc[d]["top20"] * dom_acc[d]["tokens"]) for d in primary_domains)

        result["prose_code_bpb"] = round(prim_bits / max(1, prim_bytes), 5)
        result["prose_code_top1"] = round(prim_t1 / prim_toks, 5)
        result["prose_code_top5"] = round(prim_t5 / prim_toks, 5)
        result["prose_code_top20"] = round(prim_t20 / prim_toks, 5)
        result["domain_bpb"] = dom_bpb
        result["domain_acc"] = dom_acc
        result["document_bits"] = docs_by_dom

    return result


class EmpiricalNgramBaseline:
    """Strictly fit-only smoothed empirical unigram & bigram baseline (control for Step-0 models)."""

    def __init__(self, vocab_size: int = 8192) -> None:
        self.vocab_size = int(vocab_size)
        self.unigram_logp: np.ndarray | None = None
        self.bigram_counts: dict[int, dict[int, int]] = {}
        self.bigram_totals: np.ndarray = np.zeros(vocab_size, dtype=np.float64)
        self.alpha_unigram: float = 0.5
        self.beta_backoff: float = 10.0

    def fit(self, fit_sequences: Sequence[Sequence[int]]) -> dict[str, float]:
        """Fit unigram + interpolated bigram counts strictly on fit sequences (with internal CV)."""
        n_seq = len(fit_sequences)
        val_cut = max(1, n_seq // 8)
        tr_seqs = fit_sequences[:-val_cut] if n_seq >= 8 else fit_sequences
        cv_seqs = fit_sequences[-val_cut:] if n_seq >= 8 else fit_sequences

        u_cnt = np.zeros(self.vocab_size, dtype=np.float64)
        bg: dict[int, dict[int, int]] = {}
        bg_tot = np.zeros(self.vocab_size, dtype=np.float64)
        for seq in tr_seqs:
            for k in range(1, len(seq)):
                prev_t = int(seq[k - 1])
                cur_t = int(seq[k])
                if 0 <= cur_t < self.vocab_size:
                    u_cnt[cur_t] += 1.0
                    if 0 <= prev_t < self.vocab_size:
                        row = bg.setdefault(prev_t, {})
                        row[cur_t] = row.get(cur_t, 0) + 1
                        bg_tot[prev_t] += 1.0

        # Tune additive smoothing alpha for unigram on internal CV split.
        best_a, best_ce = 0.5, float("inf")
        for a in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
            p_u = (u_cnt + a) / (u_cnt.sum() + a * self.vocab_size)
            lp_u = np.log(p_u)
            ce = 0.0
            n_t = 0
            for seq in cv_seqs:
                for tok in seq[1:]:
                    ce -= float(lp_u[int(tok)])
                    n_t += 1
            if ce / max(1, n_t) < best_ce:
                best_ce = ce / max(1, n_t)
                best_a = a
        self.alpha_unigram = best_a
        p_u_cv = (u_cnt + best_a) / (u_cnt.sum() + best_a * self.vocab_size)

        # Tune interpolation strength beta for P(y|x) = (c(x,y) + beta * P_u(y)) / (c(x) + beta).
        best_b, best_b_ce = 10.0, float("inf")
        for b in (0.5, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0):
            ce = 0.0
            n_t = 0
            for seq in cv_seqs:
                for k in range(1, len(seq)):
                    px, py = int(seq[k - 1]), int(seq[k])
                    c_xy = bg.get(px, {}).get(py, 0)
                    p_xy = (c_xy + b * p_u_cv[py]) / (bg_tot[px] + b)
                    ce -= math.log(max(1e-12, float(p_xy)))
                    n_t += 1
            if ce / max(1, n_t) < best_b_ce:
                best_b_ce = ce / max(1, n_t)
                best_b = b
        self.beta_backoff = best_b

        # Refit on 100% of fit_sequences using tuned hyperparameters.
        u_all = np.zeros(self.vocab_size, dtype=np.float64)
        self.bigram_counts = {}
        self.bigram_totals = np.zeros(self.vocab_size, dtype=np.float64)
        for seq in fit_sequences:
            for k in range(1, len(seq)):
                prev_t, cur_t = int(seq[k - 1]), int(seq[k])
                if 0 <= cur_t < self.vocab_size:
                    u_all[cur_t] += 1.0
                    if 0 <= prev_t < self.vocab_size:
                        row = self.bigram_counts.setdefault(prev_t, {})
                        row[cur_t] = row.get(cur_t, 0) + 1
                        self.bigram_totals[prev_t] += 1.0
        p_u_all = (u_all + self.alpha_unigram) / (u_all.sum() + self.alpha_unigram * self.vocab_size)
        self.unigram_logp = np.log(p_u_all)
        self._p_u = p_u_all
        self._top20_u = np.argsort(p_u_all)[-20:][::-1]
        return {"alpha_unigram": self.alpha_unigram, "beta_backoff": self.beta_backoff}

    def score_sequences(
        self,
        sequences: Sequence[Sequence[int]],
        total_bytes: int,
        *,
        order: int = 2,
    ) -> dict[str, float]:
        assert self.unigram_logp is not None
        nll = 0.0
        tot = 0
        t1 = t5 = t20 = 0
        p_u = self._p_u
        top20_u = self._top20_u
        cache_top20: dict[int, np.ndarray] = {}

        for seq in sequences:
            for k in range(1, len(seq)):
                px, py = int(seq[k - 1]), int(seq[k])
                if order == 1:
                    nll -= float(self.unigram_logp[py])
                    top = top20_u
                else:
                    row = self.bigram_counts.get(px)
                    c_xy = row.get(py, 0) if row is not None else 0
                    denom = self.bigram_totals[px] + self.beta_backoff
                    p_xy = (c_xy + self.beta_backoff * p_u[py]) / denom
                    nll -= math.log(max(1e-12, float(p_xy)))
                    top = cache_top20.get(px)
                    if top is None:
                        if row:
                            probs = (self.beta_backoff / denom) * p_u
                            for y_i, c_i in row.items():
                                probs[y_i] += c_i / denom
                            top = np.argpartition(probs, -20)[-20:]
                            top = top[np.argsort(probs[top])[::-1]]
                        else:
                            top = top20_u
                        cache_top20[px] = top
                if py == int(top[0]):
                    t1 += 1
                if py in top[:5]:
                    t5 += 1
                if py in top:
                    t20 += 1
                tot += 1
        avg_nll = nll / max(1, tot)
        return {
            "nll": round(avg_nll, 4),
            "ppl": round(math.exp(min(20.0, avg_nll)), 2),
            "bpb": round(nll / (math.log(2.0) * max(1, total_bytes)), 5),
            "top1": round(t1 / max(1, tot), 5),
            "top5": round(t5 / max(1, tot), 5),
            "top20": round(t20 / max(1, tot), 5),
            "tokens": tot,
        }

    def score_cohort(
        self,
        cohort: dict[str, Any],
        *,
        order: int = 2,
        domain_counts: dict[str, tuple[int, int]] | None = None,
        primary_domains: tuple[str, ...] = ("prose", "lua_starcoder"),
    ) -> dict[str, Any]:
        docs = _extract_doc_sequences(cohort)
        seqs = [ids[: cnt + 1] for ids, cnt in docs]
        overall = self.score_sequences(seqs, int(cohort["bytes"]), order=order)
        out: dict[str, Any] = {"overall_bpb": overall["bpb"], "overall_top1": overall["top1"], "overall_top5": overall["top5"]}
        if domain_counts is not None and len(seqs) == sum(n for n, _ in domain_counts.values()):
            cur = 0
            dom_bpb: dict[str, float] = {}
            prim_seqs: list[list[int]] = []
            prim_bytes = 0
            for dom, (n_d, d_bytes) in domain_counts.items():
                sub = seqs[cur : cur + n_d]
                s_d = self.score_sequences(sub, d_bytes, order=order)
                dom_bpb[dom] = s_d["bpb"]
                if dom in primary_domains:
                    prim_seqs.extend(sub)
                    prim_bytes += d_bytes
                cur += n_d
            prim = self.score_sequences(prim_seqs, prim_bytes, order=order)
            out["prose_code_bpb"] = prim["bpb"]
            out["prose_code_top1"] = prim["top1"]
            out["prose_code_top5"] = prim["top5"]
            out["domain_bpb"] = dom_bpb
        return out


def build_synthetic_induction_battery(
    hula_tok,
    *,
    lags: tuple[int, ...] = (4, 16, 64, 128),
    n_per_lag: int = 40,
    seed: int = 1729,
) -> list[dict[str, Any]]:
    """Build deterministic `[... A B <lag distractors> A -> B]` induction-head prompts.

    Uses ordinary non-special vocabulary tokens sampled cleanly without duplicate `A` inside
    the distractor span so any genuine induction circuit uniquely predicts `B` over distractors.
    """
    rng = np.random.default_rng(seed)
    v = hula_tok.get_vocab_size()
    added = set(hula_tok.get_added_tokens_decoder().keys())
    pool = np.array([tid for tid in range(32, v) if tid not in added], dtype=np.int64)
    prompts: list[dict[str, Any]] = []

    for lag in lags:
        for idx in range(n_per_lag):
            # Sample unique tokens: prefix(4) + A + B + distractors(lag) +foil(1)
            need = 4 + 2 + lag + 1
            chosen = rng.choice(pool, size=need, replace=False).tolist()
            prefix = chosen[:4]
            tok_a, tok_b = int(chosen[4]), int(chosen[5])
            distractors = chosen[6 : 6 + lag]
            foil = int(chosen[-1])
            seq = [*prefix, tok_a, tok_b, *distractors, tok_a]
            prompts.append(
                {
                    "id": f"lag{lag}_{idx}",
                    "lag": int(lag),
                    "input_ids": seq,
                    "target_b": tok_b,
                    "foil": foil,
                    "prev_a": tok_a,
                }
            )
    return prompts


@torch.no_grad()
def score_induction_battery(
    model: nn.Module,
    battery: Sequence[dict[str, Any]],
    *,
    forward_kwargs: dict[str, Any] | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Measure Step-0 in-context induction: Top-1, Top-5, mean P(B), and P(B) > P(foil) by lag."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    by_lag: dict[int, list[dict[str, float]]] = {}
    try:
        # Group by exact sequence length (same lag => same length => zero padding!).
        grouped: dict[int, list[dict[str, Any]]] = {}
        for item in battery:
            grouped.setdefault(len(item["input_ids"]), []).append(item)

        for seq_len, items in sorted(grouped.items()):
            for st in range(0, len(items), batch_size):
                chunk = items[st : st + batch_size]
                t_in = torch.tensor([x["input_ids"] for x in chunk], dtype=torch.long, device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg = model_logits(model, t_in, forward_kwargs=forward_kwargs, intra_doc_mask=False)[:, -1, :].float()
                probs = F.softmax(lg, dim=-1)
                top5 = lg.topk(5, dim=-1).indices
                for r, item in enumerate(chunk):
                    tb = int(item["target_b"])
                    tf = int(item["foil"])
                    rec = {
                        "top1": 1.0 if int(top5[r, 0].item()) == tb else 0.0,
                        "top5": 1.0 if (top5[r] == tb).any().item() else 0.0,
                        "prob_b": float(probs[r, tb].item()),
                        "beat_foil": 1.0 if float(lg[r, tb].item()) > float(lg[r, tf].item()) else 0.0,
                        "logit_margin": float(lg[r, tb].item() - lg[r, tf].item()),
                    }
                    by_lag.setdefault(int(item["lag"]), []).append(rec)
    finally:
        model.train(was_training)

    per_lag: dict[str, dict[str, float]] = {}
    all_recs: list[dict[str, float]] = []
    for lag, recs in sorted(by_lag.items()):
        all_recs.extend(recs)
        per_lag[str(lag)] = {
            "top1": round(float(np.mean([r["top1"] for r in recs])), 4),
            "top5": round(float(np.mean([r["top5"] for r in recs])), 4),
            "prob_b": round(float(np.mean([r["prob_b"] for r in recs])), 5),
            "beat_foil": round(float(np.mean([r["beat_foil"] for r in recs])), 4),
            "logit_margin": round(float(np.mean([r["logit_margin"] for r in recs])), 3),
        }

    return {
        "overall_top1": round(float(np.mean([r["top1"] for r in all_recs])), 4),
        "overall_top5": round(float(np.mean([r["top5"] for r in all_recs])), 4),
        "overall_prob_b": round(float(np.mean([r["prob_b"] for r in all_recs])), 5),
        "overall_beat_foil": round(float(np.mean([r["beat_foil"] for r in all_recs])), 4),
        "overall_logit_margin": round(float(np.mean([r["logit_margin"] for r in all_recs])), 3),
        "by_lag": per_lag,
    }


@torch.no_grad()
def score_prontoqa_contrastive(
    model: nn.Module,
    paired_docs: Sequence[Any],
    hula_tok,
    *,
    forward_kwargs: dict[str, Any] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Contrastive log-prob PrOntoQA evaluation (`P(' True') vs P(' False')`) across all 588 pairs."""
    true_ids = hula_tok.encode(" True", add_special_tokens=False).ids
    false_ids = hula_tok.encode(" False", add_special_tokens=False).ids
    assert len(true_ids) == 2 and len(false_ids) == 2

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    t_correct = 0
    f_correct = 0
    pair_both = 0
    pair_margin_sum = 0.0
    n_pairs = len(paired_docs) // 2

    # Score full 2-token continuation log-prob for both " True" and " False" on every prompt.
    item_ok: list[bool] = []
    item_margins: list[float] = []
    try:
        # Build 2 candidates per prompt: prompt + true_ids and prompt + false_ids.
        for st in range(0, len(paired_docs), batch_size):
            chunk = paired_docs[st : st + batch_size]
            seqs: list[torch.Tensor] = []
            prompt_lens: list[int] = []
            is_true_gt: list[bool] = []
            for d in chunk:
                full_ids = d[0].tolist()
                p_ids = full_ids[:-2]
                ans = full_ids[-2:]
                is_true_gt.append(ans == true_ids)
                prompt_lens.append(len(p_ids))
                seqs.append(torch.tensor(p_ids + true_ids, dtype=torch.long))
                seqs.append(torch.tensor(p_ids + false_ids, dtype=torch.long))
            padded = pad_sequence(seqs, batch_first=True, padding_value=2).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = model_logits(model, padded[:, :-1], forward_kwargs=forward_kwargs, intra_doc_mask=False).float()
            lprobs = F.log_softmax(lg, dim=-1)
            for idx_c, (plen, gt_true) in enumerate(zip(prompt_lens, is_true_gt, strict=True)):
                r_t = 2 * idx_c
                r_f = 2 * idx_c + 1
                lp_true = float(
                    lprobs[r_t, plen - 1, true_ids[0]].item() + lprobs[r_t, plen, true_ids[1]].item()
                )
                lp_false = float(
                    lprobs[r_f, plen - 1, false_ids[0]].item() + lprobs[r_f, plen, false_ids[1]].item()
                )
                pred_true = lp_true > lp_false
                ok = pred_true == gt_true
                item_ok.append(ok)
                item_margins.append((lp_true - lp_false) if gt_true else (lp_false - lp_true))
    finally:
        model.train(was_training)

    for p_idx in range(n_pairs):
        ok_t = item_ok[2 * p_idx]
        ok_f = item_ok[2 * p_idx + 1]
        if ok_t:
            t_correct += 1
        if ok_f:
            f_correct += 1
        if ok_t and ok_f:
            pair_both += 1
        pair_margin_sum += 0.5 * (item_margins[2 * p_idx] + item_margins[2 * p_idx + 1])

    return {
        "n_pairs": n_pairs,
        "item_acc": round((t_correct + f_correct) / max(1, 2 * n_pairs), 4),
        "true_acc": round(t_correct / max(1, n_pairs), 4),
        "false_acc": round(f_correct / max(1, n_pairs), 4),
        "pair_both_acc": round(pair_both / max(1, n_pairs), 4),
        "pair_both_count": pair_both,
        "mean_logprob_margin": round(pair_margin_sum / max(1, n_pairs), 4),
    }


@torch.no_grad()
def score_lua_contrastive(
    model: nn.Module,
    lua_pairs: Sequence[dict[str, Any]],
    hula_tok,
    *,
    forward_kwargs: dict[str, Any] | None = None,
    batch_size: int = 24,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Contrastive log-prob Lua evaluation: does each side assign higher log-prob to its own true
    answer than to its twin's answer? Works continuously even at Step 0 before greedy fluency!
    """
    pairs = list(lua_pairs[:max_pairs] if max_pairs is not None else lua_pairs)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    side_ok = 0
    pair_ok = 0
    tot_sides = 0
    margins: list[float] = []

    try:
        for st in range(0, len(pairs), batch_size):
            chunk = pairs[st : st + batch_size]
            seqs: list[torch.Tensor] = []
            meta: list[tuple[int, int, list[int], list[int]]] = []
            for p in chunk:
                if "a" in p and isinstance(p["a"], dict):
                    pa_txt = p["a"]["prompt"]
                    pb_txt = p["b"]["prompt"]
                    ea_txt = str(p["a"]["answer"])
                    eb_txt = str(p["b"]["answer"])
                else:
                    pa_txt = p["prompt_a"]
                    pb_txt = p["prompt_b"]
                    ea_txt = str(p["expected_a"])
                    eb_txt = str(p["expected_b"])
                pa_ids = hula_tok.encode(pa_txt, add_special_tokens=False).ids
                pb_ids = hula_tok.encode(pb_txt, add_special_tokens=False).ids
                ea_ids = hula_tok.encode(ea_txt, add_special_tokens=False).ids
                eb_ids = hula_tok.encode(eb_txt, add_special_tokens=False).ids
                if not ea_ids or not eb_ids or ea_ids == eb_ids:
                    continue
                # 4 sequences per pair: (A+ea, A+eb, B+eb, B+ea)
                seqs.append(torch.tensor(pa_ids + ea_ids, dtype=torch.long))
                seqs.append(torch.tensor(pa_ids + eb_ids, dtype=torch.long))
                seqs.append(torch.tensor(pb_ids + eb_ids, dtype=torch.long))
                seqs.append(torch.tensor(pb_ids + ea_ids, dtype=torch.long))
                meta.append((len(pa_ids), len(pb_ids), ea_ids, eb_ids))
            if not seqs:
                continue
            padded = pad_sequence(seqs, batch_first=True, padding_value=2).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = model_logits(model, padded[:, :-1], forward_kwargs=forward_kwargs, intra_doc_mask=False).float()
            lprobs = F.log_softmax(lg, dim=-1)

            def _seq_lp(row_idx: int, plen: int, ans_ids: list[int]) -> float:
                s = 0.0
                for off, tid in enumerate(ans_ids):
                    s += float(lprobs[row_idx, plen - 1 + off, tid].item())
                return s / max(1, len(ans_ids))

            for m_i, (la, lb, ea_ids, eb_ids) in enumerate(meta):
                base = 4 * m_i
                lp_aa = _seq_lp(base + 0, la, ea_ids)
                lp_ab = _seq_lp(base + 1, la, eb_ids)
                lp_bb = _seq_lp(base + 2, lb, eb_ids)
                lp_ba = _seq_lp(base + 3, lb, ea_ids)
                ok_a = lp_aa > lp_ab
                ok_b = lp_bb > lp_ba
                side_ok += int(ok_a) + int(ok_b)
                tot_sides += 2
                if ok_a and ok_b:
                    pair_ok += 1
                margins.append(0.5 * ((lp_aa - lp_ab) + (lp_bb - lp_ba)))
    finally:
        model.train(was_training)

    n_valid = max(1, tot_sides // 2)
    return {
        "n_pairs": tot_sides // 2,
        "side_acc": round(side_ok / max(1, tot_sides), 4),
        "pair_both_acc": round(pair_ok / n_valid, 4),
        "pair_both_count": pair_ok,
        "mean_logprob_margin": round(float(np.mean(margins)) if margins else 0.0, 4),
    }


@torch.no_grad()
def generate_gallery(
    model: nn.Module,
    hula_tok,
    *,
    prompts: Sequence[tuple[str, str]] = GENERATION_GALLERY_PROMPTS,
    max_new_tokens: int = 32,
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Generate deterministic greedy continuations for the 5-prompt Step-0 qualitative gallery."""
    device = next(model.parameters()).device
    eos_id = int(getattr(getattr(model, "cfg", None), "eos_id", 1))
    was_training = model.training
    model.eval()
    gallery: dict[str, str] = {}
    try:
        for name, prompt in prompts:
            ids = hula_tok.encode(prompt, add_special_tokens=False).ids
            cur = list(ids)
            for _ in range(max_new_tokens):
                t_in = torch.tensor([cur], dtype=torch.long, device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg = model_logits(model, t_in, forward_kwargs=forward_kwargs, intra_doc_mask=False)[0, -1, :].float()
                nxt = int(lg.argmax().item())
                if nxt == eos_id:
                    break
                cur.append(nxt)
            gen_ids = cur[len(ids) :]
            gallery[name] = hula_tok.decode(gen_ids, skip_special_tokens=False)
    finally:
        model.train(was_training)
    return gallery


@torch.no_grad()
def measure_universal_spine_diagnostics(
    model: nn.Module,
    layout: Stage0Layout | None,
    t_ids_list: Sequence[Sequence[int]],
    val_indices: Sequence[int],
    h_cons_last: np.ndarray | None,
    val_mask: np.ndarray | None,
    *,
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Universal `SpineCos` and `eff_rank` via pre-final_norm hook (works on ALL Hula models!)."""
    device = next(model.parameters()).device
    norm_mod = get_final_norm_module(model)
    if norm_mod is None:
        return {"spine_cos": float("nan"), "eff_rank": float("nan")}

    was_training = model.training
    model.eval()
    captured: list[torch.Tensor] = []
    hook = norm_mod.register_forward_pre_hook(lambda _m, args: captured.append(args[0][0].detach().float()))
    chunks: list[torch.Tensor] = []
    try:
        for i in val_indices:
            ids = list(t_ids_list[i])
            if not ids:
                continue
            captured.clear()
            t_in = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                model_logits(model, t_in, forward_kwargs=forward_kwargs, intra_doc_mask=False)
            if captured:
                chunks.append(captured[-1])
    finally:
        hook.remove()
        model.train(was_training)

    if not chunks:
        return {"spine_cos": float("nan"), "eff_rank": float("nan")}

    x = torch.cat(chunks, dim=0)
    if layout is not None and h_cons_last is not None and val_mask is not None:
        tgt = torch.from_numpy(h_cons_last[val_mask]).to(device=device, dtype=torch.float32)
        if len(tgt) == len(x) and tgt.shape[1] == (layout.readout_slice.stop - layout.readout_slice.start):
            cur = x[:, layout.readout_slice]
            spine_cos = float((cur * tgt).sum() / (cur.norm() * tgt.norm()).clamp_min(1e-9))
        else:
            spine_cos = float("nan")
        x_nr = x[:, : layout.rail_start]
    else:
        spine_cos = float("nan")
        x_nr = x

    x_nr = x_nr - x_nr.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(x_nr)
    p = svals.square()
    p = p / p.sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())
    return {
        "spine_cos": round(spine_cos, 4) if math.isfinite(spine_cos) else None,
        "eff_rank": round(eff_rank, 2),
    }


@torch.no_grad()
def evaluate_anchor_passages_universal(
    model: nn.Module,
    t_ids_list: Sequence[Sequence[int]],
    indices: Sequence[int],
    hula_tok,
    *,
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Held-out anchor NLL, PPL, BPB, and Top-1/5/20 accuracy for any Hula model."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    tot_ce = 0.0
    tot_tok = 0
    tot_bytes = 0
    t1 = t5 = t20 = 0
    try:
        for i in indices:
            ids = list(t_ids_list[i])
            if len(ids) < 2:
                continue
            t_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            t_tgt = torch.tensor(ids[1:], dtype=torch.long, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = model_logits(model, t_in, forward_kwargs=forward_kwargs, intra_doc_mask=False)[0].float()
            tot_ce += float(F.cross_entropy(lg, t_tgt, reduction="sum").item())
            top20 = lg.topk(20, dim=-1).indices
            hits = top20 == t_tgt.unsqueeze(-1)
            t1 += int(hits[:, 0].sum().item())
            t5 += int(hits[:, :5].any(dim=-1).sum().item())
            t20 += int(hits.any(dim=-1).sum().item())
            tot_tok += len(ids) - 1
            if hula_tok is not None:
                rest = hula_tok.decode(ids[1:], skip_special_tokens=False)
                tot_bytes += max(1, len(rest.encode("utf-8")))
    finally:
        model.train(was_training)
    nll = tot_ce / max(1, tot_tok)
    return {
        "nll": round(nll, 4),
        "ppl": round(math.exp(min(20.0, nll)), 2),
        "bpb": round(tot_ce / (math.log(2.0) * max(1, tot_bytes)), 5),
        "top1": round(t1 / max(1, tot_tok), 5),
        "top5": round(t5 / max(1, tot_tok), 5),
        "top20": round(t20 / max(1, tot_tok), 5),
        "tokens": tot_tok,
        "bytes": tot_bytes,
    }


@dataclass
class Step0EvalBundle:
    """Reusable evaluation bundle shared across all models in a Step-0 benchmark."""

    hula_tok: Any
    t_ids_list: Sequence[Sequence[int]]
    val_indices: Sequence[int]
    induction_battery: list[dict[str, Any]]
    frozen_cohort: dict[str, Any] | None = None
    reserved_cohort: dict[str, Any] | None = None
    prontoqa_docs: Sequence[Any] | None = None
    lua_pairs: Sequence[dict[str, Any]] | None = None
    local_prose_code_docs: Sequence[tuple[str, list[int], int]] | None = None
    scratch_curve: list[tuple[float, float]] | None = None  # [(tokens_m, prose_code_bpb), ...]


def interpolate_scratch_equivalence(
    bpb: float,
    scratch_curve: Sequence[tuple[float, float]] | None,
) -> float | None:
    """Interpolate equivalent scratch training tokens (millions) for a given Step-0 BPB."""
    if not scratch_curve or not math.isfinite(bpb):
        return None
    pts = sorted(scratch_curve, key=lambda x: x[0])
    if bpb >= pts[0][1]:
        return 0.0
    for (t0, b0), (t1, b1) in zip(pts[:-1], pts[1:], strict=True):
        if b0 >= bpb >= b1 and b0 > b1:
            frac = (b0 - bpb) / (b0 - b1)
            return round(t0 + frac * (t1 - t0), 3)
    return round(pts[-1][0], 3)


@torch.no_grad()
def evaluate_step0_model(
    model: nn.Module,
    bundle: Step0EvalBundle,
    *,
    layout: Stage0Layout | None = None,
    h_cons_last: np.ndarray | None = None,
    val_mask: np.ndarray | None = None,
    forward_kwargs: dict[str, Any] | None = None,
    run_generation: bool = True,
    run_contrastive_lua: bool = True,
    run_prontoqa: bool = True,
    max_lua_pairs: int | None = 200,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Run the full 4-tier Step-0 evaluation suite on any Hula model."""
    out: dict[str, Any] = {
        "arch": getattr(model, "ARCH", type(model).__name__),
        "params": int(sum(p.numel() for p in model.parameters())),
        "forward_kwargs": dict(forward_kwargs or {}),
    }

    # Tier 1a: Held-out anchor passages
    out["anchor_val"] = evaluate_anchor_passages_universal(
        model,
        bundle.t_ids_list,
        bundle.val_indices,
        bundle.hula_tok,
        forward_kwargs=forward_kwargs,
    )

    # Tier 1b: Frozen Prose+Lua BPB cohort (Modal / full shards)
    if bundle.frozen_cohort is not None:
        out["frozen"] = score_cohort_universal(
            model,
            bundle.frozen_cohort,
            forward_kwargs=forward_kwargs,
            batch_size=batch_size,
            domain_counts=recipient_eval.DOMAINS,
            primary_domains=recipient_eval.PRIMARY,
        )
        if bundle.scratch_curve is not None and "prose_code_bpb" in out["frozen"]:
            out["scratch_eq_tokens_m"] = interpolate_scratch_equivalence(
                out["frozen"]["prose_code_bpb"], bundle.scratch_curve
            )

    # Tier 1c: Reserved 137-doc cohort
    if bundle.reserved_cohort is not None:
        out["reserved"] = score_cohort_universal(
            model,
            bundle.reserved_cohort,
            forward_kwargs=forward_kwargs,
            batch_size=batch_size,
        )

    # Tier 1d: Local quick prose+lua eval docs (used in $0 local CPU Phase 0)
    if bundle.local_prose_code_docs is not None:
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        dom_ce: dict[str, float] = {}
        dom_bytes: dict[str, int] = {}
        dom_t1: dict[str, int] = {}
        dom_t5: dict[str, int] = {}
        dom_toks: dict[str, int] = {}
        try:
            for dom, ids, nbytes in bundle.local_prose_code_docs:
                t_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                t_tgt = torch.tensor(ids[1:], dtype=torch.long, device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg = model_logits(model, t_in, forward_kwargs=forward_kwargs, intra_doc_mask=False)[0].float()
                dom_ce[dom] = dom_ce.get(dom, 0.0) + float(F.cross_entropy(lg, t_tgt, reduction="sum").item())
                top5 = lg.topk(5, dim=-1).indices
                hits = top5 == t_tgt.unsqueeze(-1)
                dom_t1[dom] = dom_t1.get(dom, 0) + int(hits[:, 0].sum().item())
                dom_t5[dom] = dom_t5.get(dom, 0) + int(hits.any(dim=-1).sum().item())
                dom_toks[dom] = dom_toks.get(dom, 0) + len(ids) - 1
                dom_bytes[dom] = dom_bytes.get(dom, 0) + nbytes
        finally:
            model.train(was_training)
        tot_ce = sum(dom_ce.values())
        tot_b = max(1, sum(dom_bytes.values()))
        tot_t = max(1, sum(dom_toks.values()))
        out["local_eval"] = {
            "pooled_bpb": round(tot_ce / (math.log(2.0) * tot_b), 5),
            "pooled_top1": round(sum(dom_t1.values()) / tot_t, 5),
            "pooled_top5": round(sum(dom_t5.values()) / tot_t, 5),
            "by_domain": {
                d: {
                    "bpb": round(dom_ce[d] / (math.log(2.0) * max(1, dom_bytes[d])), 5),
                    "top1": round(dom_t1[d] / max(1, dom_toks[d]), 5),
                    "top5": round(dom_t5[d] / max(1, dom_toks[d]), 5),
                }
                for d in dom_ce
            },
        }

    # Tier 2: Synthetic in-context copy / induction battery
    out["induction"] = score_induction_battery(
        model,
        bundle.induction_battery,
        forward_kwargs=forward_kwargs,
    )

    # Tier 3: Contrastive PrOntoQA & Lua + Raw Generation Gallery
    if run_prontoqa and bundle.prontoqa_docs is not None:
        out["prontoqa_contrastive"] = score_prontoqa_contrastive(
            model,
            bundle.prontoqa_docs,
            bundle.hula_tok,
            forward_kwargs=forward_kwargs,
        )
    if run_contrastive_lua and bundle.lua_pairs is not None:
        out["lua_contrastive"] = score_lua_contrastive(
            model,
            bundle.lua_pairs,
            bundle.hula_tok,
            forward_kwargs=forward_kwargs,
            max_pairs=max_lua_pairs,
        )
    if run_generation:
        out["generation_gallery"] = generate_gallery(
            model,
            bundle.hula_tok,
            forward_kwargs=forward_kwargs,
        )

    # Tier 4: SpineCos & Effective Rank
    out["diagnostics"] = measure_universal_spine_diagnostics(
        model,
        layout,
        bundle.t_ids_list,
        bundle.val_indices,
        h_cons_last,
        val_mask,
        forward_kwargs=forward_kwargs,
    )
    return out
