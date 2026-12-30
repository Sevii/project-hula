"""Pure FP32-math PyTorch ground-truth reference oracles for Nautilus-24M (`nautilus24`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

STACK_MODE_TO_ID = {
    "normal": 0,
    "flat_register": 1,
    "fifo_corrupt": 2,
    "max_depth_2": 3,
}


def nautilus_stack_read_top_ref(chambers: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Read Top-of-Stack `[..., S * ds]` in strict FP32 from `chambers [..., S, D, ds]` and `alpha [..., S, D]`."""
    lead = chambers.shape[:-3]
    s, _d, ds = chambers.shape[-3:]
    with torch.autocast(device_type=chambers.device.type, enabled=False):
        out = torch.einsum("...sd,...sdc->...sc", alpha.float(), chambers.float())
    return out.reshape(*lead, s * ds)


def nautilus_stack_update_ref(
    chambers: torch.Tensor,
    alpha: torch.Tensor,
    logits: torch.Tensor,
    v_new: torch.Tensor,
    tau: torch.Tensor,
    mode_id: int = 0,
    use_ste: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for O(D) Chambered Dual-Stack Pushdown transition + occupancy-corrected write."""
    orig_dtype = chambers.dtype
    depth = chambers.shape[-2]
    with torch.autocast(device_type=chambers.device.type, enabled=False):
        alpha_f = alpha.float()
        lg = logits.float()
        if mode_id == 1:  # flat_register
            lg = lg.clone()
            lg[..., 0] = -1e9
            lg[..., 1] = -1e9

        t = tau.float().clamp_min(1e-3)
        probs = F.softmax(lg / t, dim=-1)
        if use_ste:
            hard = F.one_hot(probs.argmax(dim=-1), num_classes=4).to(probs.dtype)
            probs = probs + (hard - probs).detach()

        p_push, p_pop, p_rep, p_noop = probs.unbind(dim=-1)

        max_idx = 1 if mode_id == 3 else (depth - 1)
        alpha_up = F.pad(alpha_f[..., :-1], (1, 0))
        if max_idx < depth - 1:
            overflow = alpha_f[..., max_idx:].sum(dim=-1)
            alpha_up = alpha_up.clone()
            alpha_up[..., max_idx] = alpha_up[..., max_idx] + overflow
            alpha_up[..., max_idx + 1 :] = 0.0
        else:
            alpha_up = alpha_up.clone()
            alpha_up[..., max_idx] = alpha_up[..., max_idx] + alpha_f[..., max_idx]

        alpha_dn = F.pad(alpha_f[..., 1:], (0, 1))
        alpha_dn = alpha_dn.clone()
        alpha_dn[..., 0] = alpha_dn[..., 0] + alpha_f[..., 0]

        if mode_id == 2:  # fifo_corrupt
            alpha_pop_target = torch.zeros_like(alpha_f)
            alpha_pop_target[..., 0] = 1.0
        else:
            alpha_pop_target = alpha_dn

        alpha_raw = (
            p_push.unsqueeze(-1) * alpha_up
            + p_pop.unsqueeze(-1) * alpha_pop_target
            + (p_rep + p_noop).unsqueeze(-1) * alpha_f
        )
        alpha_next = alpha_raw / alpha_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        occ_next = torch.flip(torch.cumsum(torch.flip(alpha_raw, dims=(-1,)), dim=-1), dims=(-1,))
        w_addr = (p_push.unsqueeze(-1) * alpha_up + p_rep.unsqueeze(-1) * alpha_f).clamp_min(0.0)
        live = occ_next > 0.0
        safe_occ = torch.where(live, occ_next.clamp_min(1e-12), torch.ones_like(occ_next))
        w_eff = torch.where(live, (w_addr / safe_occ).clamp(0.0, 1.0), torch.zeros_like(w_addr))

        chambers_next = (
            (1.0 - w_eff.unsqueeze(-1)) * chambers.float() + w_eff.unsqueeze(-1) * v_new.float().unsqueeze(-2)
        ).to(orig_dtype)
    return chambers_next, alpha_next, probs


def nautilus_moe_decode_ref(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 reference for Nautilus-24M routed-only Micro-MoE decode (`E=32, S=0, d_expert=240, top_k=3`)."""
    orig_dtype = z.dtype
    zf = z.float()
    wf = weights.float()
    n_tok, k = idx.shape
    y_rt = torch.zeros_like(zf)
    for n in range(n_tok):
        for j in range(k):
            e = int(idx[n, j].item())
            g = F.linear(zf[n : n + 1], r_gate[e].float())
            u = F.linear(zf[n : n + 1], r_up[e].float())
            o = F.linear(F.silu(g) * u, r_down[e].float())
            y_rt[n] += wf[n, j] * o[0]
    return y_rt.to(orig_dtype)


def nautilus_qnorm_partial_rope_pack_ref(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused `transpose(1,2) + PerHeadRMSNorm + partial RoPE`: `[B, T, H, D] -> [B, H, T, D]`."""
    orig_dtype = q_in.dtype
    qf = q_in.float()
    rstd = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    q_norm = qf * rstd * weight.float()

    c = cos[..., : rotary_dim // 2].float()
    s = sin[..., : rotary_dim // 2].float()
    if c.ndim == 2:
        c = c[None, :, None, :]
        s = s[None, :, None, :]
    elif c.ndim == 4:
        c = c.transpose(1, 2)
        s = s.transpose(1, 2)

    qr = q_norm[..., :rotary_dim]
    q1 = qr[..., 0::2]
    q2 = qr[..., 1::2]
    q_rot = torch.stack((q1 * c - q2 * s, q1 * s + q2 * c), dim=-1).flatten(-2)
    q_out = torch.cat((q_rot, q_norm[..., rotary_dim:]), dim=-1) if rotary_dim < q_in.shape[-1] else q_rot
    return q_out.transpose(1, 2).contiguous().to(orig_dtype)


def nautilus_dual_rms_cat_ref(
    a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Fused `concat(rms_free(a), rms_free(b), dim=-1)` with FP32 internal math."""
    target = a.dtype if out_dtype is None else out_dtype
    af = a.float()
    bf = b.float()
    ra = torch.rsqrt(af.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    rb = torch.rsqrt(bf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return torch.cat((af * ra, bf * rb), dim=-1).to(target)


def nautilus_convex_anchor_blend_ref(
    h: torch.Tensor, anchor: torch.Tensor, gate_logits: torch.Tensor
) -> torch.Tensor:
    """Fused `(1 - sigmoid(g)) * h + sigmoid(g) * anchor` in FP32, cast back to `h.dtype`."""
    g = torch.sigmoid(gate_logits.float())
    return ((1.0 - g) * h.float() + g * anchor.float()).to(h.dtype)


def nautilus_rms_free_ref(x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Parameter-free RMSNorm on the last dimension with FP32 accumulation."""
    target = x.dtype if out_dtype is None else out_dtype
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd).to(target)
