"""Spine retention, residual-energy, and Dual-Organ Knockout diagnostics for Stage-0 grafts."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from models.loop30.model import Loop30Transformer
from shared.spectral_graft.stage0_loop30 import Stage0Layout


@torch.no_grad()
def measure_spine_diagnostics(
    model: Loop30Transformer,
    layout: Stage0Layout,
    t_ids_list: Sequence[Sequence[int]],
    val_indices: Sequence[int],
    h_cons_last: np.ndarray,
    val_mask: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    """Measure spine alignment (`spine_cos`), free-complement energy share, rail drift, and eff-rank."""
    was_training = model.training
    model.eval()
    try:
        # Capture pre-final_norm residual state via forward_pre_hook on final_norm
        # (Loop30 calls _causal_block_forward directly rather than TransformerBlock.forward).
        pre_final: list[torch.Tensor] = []
        hook = model.final_norm.register_forward_pre_hook(
            lambda _m, args: pre_final.append(args[0][0].detach().float())
        )
        chunks: list[torch.Tensor] = []
        try:
            for i in val_indices:
                ids = list(t_ids_list[i])
                if not ids:
                    continue
                pre_final.clear()
                t_in = torch.tensor([ids], dtype=torch.long, device=device)
                model.forward_hidden(t_in, intra_doc_mask=False, use_flex_mask=False)
                chunks.append(pre_final[-1])
        finally:
            hook.remove()

        x = torch.cat(chunks, dim=0)  # [N_val, d_model]
        r_sl = layout.readout_slice
        f_sl = layout.free_slice
        sp_sl = layout.spine_slice

        # Spine alignment against original Step-0 consensus trajectory on held-out passages.
        tgt = torch.from_numpy(h_cons_last[val_mask]).to(device=device, dtype=torch.float32)
        if len(tgt) == len(x):
            cur = x[:, r_sl]
            spine_cos = float(
                (cur * tgt).sum() / (cur.norm() * tgt.norm()).clamp_min(1e-9)
            )
        else:
            spine_cos = float("nan")

        # Residual energy split (excluding ballast rail so percentages reflect semantic dims).
        e_spine = float(x[:, sp_sl].square().sum().item())
        e_readout = float(x[:, r_sl].square().sum().item()) if r_sl != sp_sl else 0.0
        e_free = float(x[:, f_sl].square().sum().item())
        e_non_rail = max(1e-9, e_spine + e_readout + e_free)
        dial_resid_pct = 100.0 * e_free / e_non_rail

        # Effective rank (exp entropy of squared singular values) of non-rail states.
        x_nr = x[:, : layout.rail_start]
        x_nr = x_nr - x_nr.mean(dim=0, keepdim=True)
        svals = torch.linalg.svdvals(x_nr)
        p = svals.square()
        p = p / p.sum().clamp_min(1e-12)
        eff_rank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())

        # Ballast rail stability in embedding table and final residual stream.
        emb_rail = model.tok_emb.weight[:, layout.d_star].detach().float()
        emb_rail_drift = float((emb_rail - layout.b0).abs().mean().item() / layout.b0)
        resid_rail_drift = float((x[:, layout.d_star] - layout.b0).abs().mean().item() / layout.b0)
    finally:
        model.train(was_training)

    return {
        "spine_cos": round(spine_cos, 4),
        "dial_resid_pct": round(dial_resid_pct, 2),
        "eff_rank": round(eff_rank, 2),
        "emb_rail_drift": round(emb_rail_drift, 5),
        "resid_rail_drift": round(resid_rail_drift, 5),
    }


@torch.no_grad()
def dual_organ_knockout(
    model: Loop30Transformer,
    cohort: dict[str, Any],
    layout: Stage0Layout,
    *,
    batch_size: int = 2,
) -> dict[str, dict[str, float]]:
    """Measure Dual-Organ Knockout at readout: Intact vs Delete-Spine vs Delete-Free-Complement.

    Evaluates on the exact BPB cohort by zeroing either the grafted readout/spine dimensions
    or the free-complement dimensions right before the tied readout projection.
    """
    x_all, mask_all, nbytes = cohort["tokens"], cohort["mask"], cohort["bytes"]
    device = model.tok_emb.weight.device
    was_training = model.training
    model.eval()

    d_m = model.cfg.d_model
    keep_intact = torch.ones(d_m, device=device, dtype=torch.float32)

    keep_no_spine = torch.ones(d_m, device=device, dtype=torch.float32)
    keep_no_spine[layout.spine_slice] = 0.0
    keep_no_spine[layout.readout_slice] = 0.0

    keep_no_free = torch.ones(d_m, device=device, dtype=torch.float32)
    keep_no_free[layout.free_slice] = 0.0

    masks = {
        "intact": keep_intact,
        "del_spine": keep_no_spine,
        "del_free": keep_no_free,
    }
    sums = {k: 0.0 for k in masks}
    tok_count = 0

    try:
        for ids, eligible in zip(x_all.split(batch_size), mask_all.split(batch_size), strict=True):
            ids = ids.to(device)
            valid = eligible[:, 1:].to(device)
            targets = ids[:, 1:][valid]
            tok_count += int(targets.numel())
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h = model.forward_hidden(ids[:, :-1], intra_doc_mask=True, use_flex_mask=False)[0]
                h_valid = h[valid].float()
                w_emb = model.tok_emb.weight.float()
            for name, m_vec in masks.items():
                logits = F.linear(h_valid * m_vec[None, :], w_emb)
                sums[name] += float(F.cross_entropy(logits, targets, reduction="sum").item())
    finally:
        model.train(was_training)

    out: dict[str, dict[str, float]] = {}
    for name, ce_sum in sums.items():
        nll = ce_sum / max(1, tok_count)
        out[name] = {
            "nll": round(nll, 4),
            "ppl": round(math.exp(min(20.0, nll)), 2),
            "bpb": round(ce_sum / (math.log(2.0) * nbytes), 5),
        }
    out["ratios"] = {
        "del_spine_ppl_mult": round(out["del_spine"]["ppl"] / max(1e-6, out["intact"]["ppl"]), 2),
        "del_free_ppl_mult": round(out["del_free"]["ppl"] / max(1e-6, out["intact"]["ppl"]), 2),
    }
    return out
