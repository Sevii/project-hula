"""Memory-efficient batched PyTorch implementations of Osprey-50M ROLM refresh and route."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.osprey50.cache import chunk_partition


def osprey_rolm_refresh_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    header: int = 128,
    tail: int = 256,
    max_chunks: int = 128,
    save_summary: bool = True,
    summary_fp16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Batched exact refresh without expanding KV across query heads in full sequence space."""
    out_dtype = q.dtype
    b, h_q, d = q.shape
    _, h_kv, t, _ = k.shape
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    gqa = h_q // h_kv
    scale = 1.0 / math.sqrt(d)

    if not save_summary:
        # No summaries required: go straight to fused SDPA!
        out = F.scaled_dot_product_attention(
            q.unsqueeze(2), k, v, is_causal=False, enable_gqa=(gqa != 1)
        ).squeeze(2)
        return out.to(out_dtype), None, None, None, None

    width, n_chunks = chunk_partition(t, header, tail, max_chunks)
    middle = t - header - tail
    pad_len = n_chunks * width - middle

    # Slice middle KV without GQA replication: [B, H_kv, middle, D] -> [B, H_kv, C, W, D].
    k_mid = k[:, :, header : t - tail, :]
    v_mid = v[:, :, header : t - tail, :]
    if pad_len > 0:
        k_mid = F.pad(k_mid, (0, 0, 0, pad_len))
        v_mid = F.pad(v_mid, (0, 0, 0, pad_len))
    k_chunks = k_mid.view(b, h_kv, n_chunks, width, d)
    v_chunks = v_mid.view(b, h_kv, n_chunks, width, d)

    # Group Q as [B, H_kv, gqa, D] so scores share K/V reads across GQA query siblings.
    qg = q.float().view(b, h_kv, gqa, d)
    scores = torch.einsum("bkgd,bkcwd->bkgcw", qg, k_chunks.float()) * scale
    if pad_len > 0:
        valid_last = torch.arange(width, device=q.device) < (width - pad_len)
        scores[:, :, :, -1, :] = scores[:, :, :, -1, :].masked_fill(~valid_last, -torch.inf)

    mass = scores.logsumexp(dim=-1)  # [B, H_kv, gqa, C]
    p = (scores - mass.unsqueeze(-1)).exp()
    if pad_len > 0:
        p[:, :, :, -1, :] = p[:, :, :, -1, :].masked_fill(~valid_last, 0.0)

    values = torch.einsum("bkgcw,bkcwd->bkgcd", p, v_chunks.float()).reshape(b, h_q, n_chunks, d)
    grad = (torch.einsum("bkgcw,bkcwd->bkgcd", p, k_chunks.float()) * scale).reshape(b, h_q, n_chunks, d)
    mass = mass.reshape(b, h_q, n_chunks)

    # Exact near spans: header [0, header) + tail [t - tail, t).
    k_near = torch.cat((k[:, :, :header, :], k[:, :, t - tail :, :]), dim=2).float()
    v_near = torch.cat((v[:, :, :header, :], v[:, :, t - tail :, :]), dim=2).float()
    near_scores = (torch.einsum("bkgd,bknd->bkgn", qg, k_near) * scale).reshape(b, h_q, header + tail)

    # Single fused FP32 softmax over protected tokens + all chunk log masses.
    all_logits = torch.cat((near_scores, mass), dim=-1)
    w_all = all_logits.softmax(dim=-1)
    w_near, w_chunks = w_all.split((header + tail, n_chunks), dim=-1)
    out_near = torch.einsum("bkgn,bknd->bkgd", w_near.view(b, h_kv, gqa, header + tail), v_near).reshape(b, h_q, d)
    out_mid = torch.einsum("bhc,bhcd->bhd", w_chunks, values)
    out = (out_near + out_mid).to(out_dtype)

    if summary_fp16:
        q0 = q.to(torch.bfloat16) if q.is_cuda else q.float()
        return out, q0, mass.float(), values.to(torch.float16), grad.to(torch.float16)
    return out, q.float(), mass.float(), values.float(), grad.float()


def osprey_rolm_route_torch(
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
    """Batched ROLM routing cycle reading ONLY the winning chunk + protected near spans."""
    out_dtype = q.dtype
    b, h_q, d = q.shape
    _, h_kv, t, _ = k.shape
    gqa = h_q // h_kv
    scale = 1.0 / math.sqrt(d)

    qf = q.float()
    dq = qf - q0.float()
    mass = m0.float() + torch.einsum("bhd,bhcd->bhc", dq, g0.float())
    best = mass.argmax(dim=-1)  # [B, H_q]

    width, n_chunks = chunk_partition(t, header, tail, max_chunks)
    middle = t - header - tail
    values = v0.float()

    if not frozen_reuse:
        # Gather ONLY the winning chunk [B, H_q, width] from global K/V (no full-sequence copy!).
        starts = header + best * width  # [B, H_q]
        offs = torch.arange(width, device=q.device).view(1, 1, width)
        tok_pos = starts.unsqueeze(-1) + offs  # [B, H_q, width]
        valid = tok_pos < (t - tail)
        clamped = tok_pos.clamp_max(t - tail - 1)

        kv_head = (torch.arange(h_q, device=q.device) // gqa).view(1, h_q, 1).expand(b, -1, width)
        b_idx = torch.arange(b, device=q.device).view(b, 1, 1).expand(-1, h_q, width)
        k_win = k[b_idx, kv_head, clamped].float()  # [B, H_q, width, D]
        v_win = v[b_idx, kv_head, clamped].float()  # [B, H_q, width, D]

        s_win = (torch.einsum("bhd,bhwd->bhw", qf, k_win) * scale).masked_fill(~valid, -torch.inf)
        m_win = s_win.logsumexp(dim=-1, keepdim=True)
        p_win = (s_win - m_win).exp().masked_fill(~valid, 0.0)
        o_win = torch.einsum("bhw,bhwd->bhd", p_win, v_win).unsqueeze(2)

        mass = mass.scatter(2, best.unsqueeze(-1), m_win)
        values = values.scatter(2, best.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, d), o_win)

    k_near = torch.cat((k[:, :, :header, :], k[:, :, t - tail :, :]), dim=2).float()
    v_near = torch.cat((v[:, :, :header, :], v[:, :, t - tail :, :]), dim=2).float()
    qg = qf.view(b, h_kv, gqa, d)
    near_scores = (torch.einsum("bkgd,bknd->bkgn", qg, k_near) * scale).reshape(b, h_q, header + tail)

    all_logits = torch.cat((near_scores, mass), dim=-1)
    w_all = all_logits.softmax(dim=-1)
    w_near, w_chunks = w_all.split((header + tail, n_chunks), dim=-1)
    out_near = torch.einsum("bkgn,bknd->bkgd", w_near.view(b, h_kv, gqa, header + tail), v_near).reshape(b, h_q, d)
    out_mid = torch.einsum("bhc,bhcd->bhd", w_chunks, values)
    return (out_near + out_mid).to(out_dtype), best


def osprey_compare_raptor_decode_torch(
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
    """PyTorch fallback for Gear B dense + top-k routed SwiGLU + 4-lane writeback."""
    d_in = diff_in.reshape(-1, diff_in.shape[-1]).to(d_gate.dtype)
    c_in = ctx_in.reshape(-1, ctx_in.shape[-1]).to(d_up.dtype)
    dense = F.linear(F.silu(F.linear(d_in, d_gate)) * F.linear(c_in, d_up), d_down)
    sel = idx.reshape(-1)
    k = sel.numel()
    z_d = d_in.expand(k, -1).unsqueeze(-1)
    z_c = c_in.expand(k, -1).unsqueeze(-1)
    g_k = torch.bmm(r_gate[sel].to(d_in.dtype), z_d).squeeze(-1)
    u_k = torch.bmm(r_up[sel].to(c_in.dtype), z_c).squeeze(-1)
    act_k = F.silu(g_k) * u_k
    out_k = torch.bmm(r_down[sel].to(act_k.dtype), act_k.unsqueeze(-1)).squeeze(-1)
    routed = (out_k * moe_w.reshape(k, 1).to(out_k.dtype)).sum(dim=0, keepdim=True)
    upd = (dense + routed).float().view(*lanes.shape[:-2], 1, lanes.shape[-1])
    return (lanes.float() + write_w.float().unsqueeze(-1) * upd).to(lanes.dtype)

