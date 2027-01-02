"""Pure FP32 reference implementations of Osprey-50M ROLM refresh and route attention."""

from __future__ import annotations

import math

import torch

from models.osprey50.cache import chunk_partition


def _chunk_stats_ref(
    q: torch.Tensor,
    k_g: torch.Tensor,
    v_g: torch.Tensor,
    indices: torch.Tensor,
    valid: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP32 `(mass, out, p, keys)` for chunk index tiles.

    q: [B, H, D]
    k_g, v_g: [B, H, T, D] (already GQA-expanded to H_q)
    indices: [B, H, C, W]
    valid: [B, H, C, W]
    """
    b, h, c, w = indices.shape
    d = q.shape[-1]
    flat_idx = indices.reshape(b, h, c * w).unsqueeze(-1).expand(-1, -1, -1, d)
    keys = k_g.gather(2, flat_idx).view(b, h, c, w, d)
    vals = v_g.gather(2, flat_idx).view(b, h, c, w, d)
    scores = torch.einsum("bhd,bhcwd->bhcw", q, keys) * scale
    scores = scores.masked_fill(~valid, -torch.inf)
    mass = scores.logsumexp(dim=-1)
    p = (scores - mass.unsqueeze(-1)).exp()
    p = p.masked_fill(~valid, 0.0)
    out = torch.einsum("bhcw,bhcwd->bhcd", p, vals)
    return mass, out, p, keys


def osprey_rolm_refresh_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    header: int = 128,
    tail: int = 256,
    max_chunks: int = 128,
    save_summary: bool = True,
    summary_fp16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Full exact read over `[0, T)` that also builds ROLM chunk summaries for `[header, T - tail)`.

    Inputs:
      q: [B, H_q, D]
      k, v: [B, H_kv, T, D]
    Returns:
      `(out[B, H_q, D], q0, m0, v0, g0)` (anchor tensors are None when `save_summary=False`).
    """
    out_dtype = q.dtype
    b, h_q, d = q.shape
    _, h_kv, t, _ = k.shape
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    gqa = h_q // h_kv
    scale = 1.0 / math.sqrt(d)

    qf = q.float()
    kf = k.float().repeat_interleave(gqa, dim=1)
    vf = v.float().repeat_interleave(gqa, dim=1)

    width, n_chunks = chunk_partition(t, header, tail, max_chunks)
    middle = t - header - tail
    offsets = torch.arange(n_chunks * width, device=q.device).view(n_chunks, width)
    valid = (offsets < middle).view(1, 1, n_chunks, width).expand(b, h_q, -1, -1)
    indices = (header + offsets.clamp_max(middle - 1)).view(1, 1, n_chunks, width).expand(b, h_q, -1, -1)

    mass, values, p, keys = _chunk_stats_ref(qf, kf, vf, indices, valid, scale)

    near_idx = torch.cat(
        (
            torch.arange(header, device=q.device),
            torch.arange(t - tail, t, device=q.device),
        )
    )
    k_near = kf[:, :, near_idx, :]
    v_near = vf[:, :, near_idx, :]
    near_scores = torch.einsum("bhd,bhnd->bhn", qf, k_near) * scale
    weights = torch.cat((near_scores, mass), dim=-1).softmax(dim=-1)
    out = torch.einsum("bhn,bhnd->bhd", weights, torch.cat((v_near, values), dim=2)).to(out_dtype)

    if not save_summary:
        return out, None, None, None, None

    grad = torch.einsum("bhcw,bhcwd->bhcd", p, keys) * scale
    if summary_fp16:
        q0 = q.to(torch.bfloat16) if q.is_cuda else q.float()
        return out, q0, mass.float(), values.to(torch.float16), grad.to(torch.float16)
    return out, qf, mass.float(), values.float(), grad.float()


def osprey_rolm_route_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q0: torch.Tensor,
    m0: torch.Tensor,
    v0: torch.Tensor,
    g0: torch.Tensor,
    *,
    header: int = 128,
    tail: int = 256,
    max_chunks: int = 128,
    frozen_reuse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ROLM routing cycle: Taylor-update chunk log masses, reread winning chunk, fuse exact near spans.

    Returns `(out[B, H_q, D], best_chunk[B, H_q])`. Never mutates `m0, v0, g0`.
    """
    out_dtype = q.dtype
    b, h_q, d = q.shape
    _, h_kv, t, _ = k.shape
    gqa = h_q // h_kv
    scale = 1.0 / math.sqrt(d)

    qf = q.float()
    q0f = q0.float()
    m0f = m0.float()
    v0f = v0.float()
    g0f = g0.float()
    kf = k.float().repeat_interleave(gqa, dim=1)
    vf = v.float().repeat_interleave(gqa, dim=1)

    width, n_chunks = chunk_partition(t, header, tail, max_chunks)
    middle = t - header - tail
    offsets = torch.arange(n_chunks * width, device=q.device).view(n_chunks, width)
    valid_all = offsets < middle
    idx_all = header + offsets.clamp_max(middle - 1)

    mass = m0f + torch.einsum("bhd,bhcd->bhc", qf - q0f, g0f)
    best = mass.argmax(dim=-1)  # [B, H_q]

    if not frozen_reuse:
        sel_idx = idx_all[best].unsqueeze(2)  # [B, H_q, 1, W]
        sel_valid = valid_all[best].unsqueeze(2)  # [B, H_q, 1, W]
        m_best, v_best, _, _ = _chunk_stats_ref(qf, kf, vf, sel_idx, sel_valid, scale)
        mass = mass.scatter(2, best.unsqueeze(-1), m_best)
        values = v0f.scatter(2, best.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, d), v_best)
    else:
        values = v0f

    near_idx = torch.cat(
        (
            torch.arange(header, device=q.device),
            torch.arange(t - tail, t, device=q.device),
        )
    )
    k_near = kf[:, :, near_idx, :]
    v_near = vf[:, :, near_idx, :]
    near_scores = torch.einsum("bhd,bhnd->bhn", qf, k_near) * scale
    weights = torch.cat((near_scores, mass), dim=-1).softmax(dim=-1)
    out = torch.einsum("bhn,bhnd->bhd", weights, torch.cat((v_near, values), dim=2)).to(out_dtype)
    return out, best


def osprey_compare_raptor_decode_ref(
    lanes: torch.Tensor,
    diff_in: torch.Tensor,
    ctx_in: torch.Tensor,
    write_w: torch.Tensor,
    idx: torch.Tensor,
    moe_w: torch.Tensor,
    d_gate: torch.Tensor,
    d_up: torch.Tensor,
    d_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    """FP32 reference for Gear B dense + top-k routed SwiGLU + 4-lane writeback (N=1 decode)."""
    import torch.nn.functional as F

    df = diff_in.reshape(-1, diff_in.shape[-1]).float()
    cf = ctx_in.reshape(-1, ctx_in.shape[-1]).float()
    dense = F.linear(F.silu(F.linear(df, d_gate.float())) * F.linear(cf, d_up.float()), d_down.float())
    routed = torch.zeros_like(dense)
    sel = idx.reshape(-1).tolist()
    ws = moe_w.reshape(-1).float().tolist()
    for e_id, w in zip(sel, ws, strict=True):
        act = F.silu(F.linear(df, r_gate[e_id].float())) * F.linear(cf, r_up[e_id].float())
        routed = routed + w * F.linear(act, r_down[e_id].float())
    upd = (dense + routed).view(*lanes.shape[:-2], 1, lanes.shape[-1])
    delta = write_w.float().unsqueeze(-1) * upd
    return (lanes.float() + delta).to(lanes.dtype)

