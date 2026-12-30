"""Pure FP32 reference implementations for all Scorpion-32M custom ops."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _rms_free(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))


def scorpion_mhc_read_norm_ref(
    lanes: torch.Tensor, alpha_a: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    orig_dtype = lanes.dtype
    with torch.autocast(device_type=lanes.device.type, enabled=False):
        u_a = (lanes.float() * alpha_a.float().unsqueeze(-1)).sum(dim=-2)
        z_a = _rms_free(u_a, eps) * norm_w.float()
    return z_a.to(orig_dtype)


def scorpion_q_norm_rope_ref(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_dtype = q_proj.dtype
    with torch.autocast(device_type=q_proj.device.type, enabled=False):
        q = q_proj.float().transpose(1, 2)
        q = _rms_free(q, eps) * q_norm_w.float()
        if rotary_dim > 0:
            half = rotary_dim // 2
            c = cos.float()[..., :half]
            s = sin.float()[..., :half]
            qr = q[..., :rotary_dim]
            q1, q2 = qr[..., 0::2], qr[..., 1::2]
            yr = torch.stack((q1 * c - q2 * s, q1 * s + q2 * c), dim=-1).flatten(-2)
            q = yr if rotary_dim == q.shape[-1] else torch.cat((yr, q[..., rotary_dim:]), dim=-1)
    return q.to(orig_dtype)


def scorpion_belief_orth_norm_ref(
    u_pos: torch.Tensor,
    tok_emb_w: torch.Tensor,
    top1_ids: torch.Tensor,
    attn_norm_w: torch.Tensor,
    mode_id: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = u_pos.dtype
    with torch.autocast(device_type=u_pos.device.type, enabled=False):
        with torch.no_grad():
            v = F.normalize(tok_emb_w.detach()[top1_ids.long()].float(), dim=-1, eps=1e-6)
        up = u_pos.float()
        proj = (up * v).sum(dim=-1, keepdim=True) * v
        u_orth = proj if mode_id == 1 else (up - proj)
        z_a = _rms_free(u_orth, eps) * attn_norm_w.float()
    return u_orth.to(orig_dtype), z_a.to(orig_dtype)


def scorpion_mlp_norm_delta_cat_ref(
    h: torch.Tensor, h_sync: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = h.dtype
    with torch.autocast(device_type=h.device.type, enabled=False):
        hf = h.float()
        zm = _rms_free(hf, eps) * norm_w.float()
        dl = _rms_free(hf - h_sync.float(), eps)
        ri = torch.cat((zm, dl), dim=-1)
    return zm.to(orig_dtype), ri.to(orig_dtype)


def scorpion_moe_permute_ref(
    z_flat: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = idx.shape
    flat_idx = idx.reshape(-1).long()
    order = torch.argsort(flat_idx, stable=True)
    sorted_exp = flat_idx[order]
    sorted_tok = torch.div(order, k, rounding_mode="floor").to(torch.int32)
    tok_to_sorted = torch.empty((n * k,), dtype=torch.int32, device=z_flat.device)
    tok_to_sorted[order] = torch.arange(n * k, dtype=torch.int32, device=z_flat.device)
    tok_to_sorted = tok_to_sorted.view(n, k)
    offs = torch.cumsum(torch.bincount(sorted_exp, minlength=n_experts), dim=0, dtype=torch.int32)
    sorted_z = z_flat.index_select(0, sorted_tok.long()).contiguous()
    return sorted_z, offs, sorted_tok, tok_to_sorted


def scorpion_swiglu_interleaved_ref(gu: torch.Tensor) -> torch.Tensor:
    orig_dtype = gu.dtype
    with torch.autocast(device_type=gu.device.type, enabled=False):
        g, u = gu.float().chunk(2, dim=-1)
        out = F.silu(g) * u
    return out.to(orig_dtype)


def scorpion_moe_unpermute_add_ref(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    sorted_tok: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor | None = None,
) -> torch.Tensor:
    del sorted_tok
    orig_dtype = h_resid.dtype
    k = tok_to_sorted.shape[1]
    with torch.autocast(device_type=h_resid.device.type, enabled=False):
        sf = sorted_out.float()
        wf = weights.float()
        acc = wf[:, 0:1] * sf[tok_to_sorted[:, 0].long()]
        if k > 1:
            acc = acc + wf[:, 1:2] * sf[tok_to_sorted[:, 1].long()]
        out = h_resid.float() + acc
        if y_shared is not None:
            out = out + y_shared.float()
    return out.to(orig_dtype)


def scorpion_referee_rms_cat_ref(u_pos: torch.Tensor, u_neg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = u_pos.dtype
    with torch.autocast(device_type=u_pos.device.type, enabled=False):
        up = u_pos.float()
        un = u_neg.float()
        out = torch.cat((_rms_free(up, eps), _rms_free(un, eps), _rms_free(up - un, eps)), dim=-1)
    return out.to(orig_dtype)


def scorpion_referee_merge_delta_ref(
    gate_raw: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor, u_m: torch.Tensor, veto: bool = False
) -> torch.Tensor:
    orig_dtype = u_pos.dtype
    with torch.autocast(device_type=u_pos.device.type, enabled=False):
        up = u_pos.float()
        un = u_neg.float()
        g = torch.full_like(up, 0.5) if veto else torch.sigmoid(gate_raw.float())
        out = (g * up + (1.0 - g) * un) - u_m.float()
    return out.to(orig_dtype)


def scorpion_lane_pool_ref(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    orig_dtype = lanes.dtype
    with torch.autocast(device_type=lanes.device.type, enabled=False):
        lf = lanes.float()
        normed = _rms_free(lf, eps)
        scores = torch.einsum("...kd,kd->...k", normed, w_ro.float()) + b_ro.float()
        w_out = F.softmax(scores, dim=-1)
        out = (lf * w_out.unsqueeze(-1)).sum(dim=-2)
    return out.to(orig_dtype)


def scorpion_belief_probe_orth_decode_ref(
    u_pos: torch.Tensor,
    final_norm_w: torch.Tensor,
    tok_emb_w: torch.Tensor,
    sk_attn_norm_w: torch.Tensor,
    mode_id: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_dtype = u_pos.dtype
    with torch.autocast(device_type=u_pos.device.type, enabled=False):
        up = u_pos.float()
        h_probe = _rms_free(up, eps) * final_norm_w.float()
        top1 = F.linear(h_probe, tok_emb_w.float()).argmax(dim=-1)
        v = F.normalize(tok_emb_w[top1].float(), dim=-1, eps=1e-6)
        proj = (up * v).sum(dim=-1, keepdim=True) * v
        u_orth = proj if mode_id == 1 else (up - proj)
        za = _rms_free(u_orth, eps) * sk_attn_norm_w.float()
    return u_orth.to(orig_dtype), za.to(orig_dtype), top1


def scorpion_skeptic_moe_decode_ref(
    e_neg: torch.Tensor,
    h_sync: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    router_w: torch.Tensor,
    lb_bias: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
    frozen_e: int = -1,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = e_neg.dtype
    with torch.autocast(device_type=e_neg.device.type, enabled=False):
        hf = e_neg.float()
        zm = _rms_free(hf, eps) * mlp_norm_w.float()
        dl = _rms_free(hf - h_sync.float(), eps)
        logits = F.linear(torch.cat((zm, dl), dim=-1), router_w.float())
        if frozen_e >= 0:
            idx = torch.tensor([[frozen_e]], dtype=torch.long, device=e_neg.device)
        else:
            idx = torch.topk(logits + lb_bias.float(), k=1, dim=-1).indices
        w = F.softmax(logits, dim=-1).gather(-1, idx)
        e = int(idx[0, 0].item())
        y = F.linear(F.silu(F.linear(zm, r_gate[e].float())) * F.linear(zm, r_up[e].float()), r_down[e].float())
        out = hf + w * y
    return out.to(orig_dtype), idx


def scorpion_referee_decode_ref(
    u_pos: torch.Tensor,
    u_neg: torch.Tensor,
    u_m: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    veto: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_dtype = u_pos.dtype
    with torch.autocast(device_type=u_pos.device.type, enabled=False):
        up = u_pos.float()
        un = u_neg.float()
        if veto:
            g = torch.full_like(up, 0.5)
        else:
            ri = torch.cat((_rms_free(up, eps), _rms_free(un, eps), _rms_free(up - un, eps)), dim=-1)
            z = F.silu(F.linear(ri, w_down.float()))
            g = torch.sigmoid(F.linear(z, w_up.float(), b_up.float()))
        out = (g * up + (1.0 - g) * un) - u_m.float()
    return out.to(orig_dtype)
