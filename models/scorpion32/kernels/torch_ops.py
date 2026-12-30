"""PyTorch baseline implementations for Scorpion-32M custom ops."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.scorpion32.kernels import reference


def scorpion_mhc_read_norm_torch(
    lanes: torch.Tensor, alpha_a: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    u_a = (lanes.float() * alpha_a.float().unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)
    return F.rms_norm(u_a, (u_a.shape[-1],), norm_w.to(u_a.dtype), float(eps))


def scorpion_q_norm_rope_torch(
    q_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    q = q_proj.transpose(1, 2)
    q = F.rms_norm(q, (q.shape[-1],), q_norm_w.to(q.dtype), float(eps))
    if rotary_dim == 0:
        return q
    half = rotary_dim // 2
    c = cos[..., :half].to(q.dtype)
    s = sin[..., :half].to(q.dtype)
    qr = q[..., :rotary_dim]
    q1, q2 = qr[..., 0::2], qr[..., 1::2]
    yr = torch.stack((q1 * c - q2 * s, q1 * s + q2 * c), dim=-1).flatten(-2)
    return yr if rotary_dim == q.shape[-1] else torch.cat((yr, q[..., rotary_dim:]), dim=-1)


def scorpion_belief_orth_norm_torch(
    u_pos: torch.Tensor,
    tok_emb_w: torch.Tensor,
    top1_ids: torch.Tensor,
    attn_norm_w: torch.Tensor,
    mode_id: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        v = F.normalize(tok_emb_w[top1_ids].float(), dim=-1, eps=1e-6)
    with torch.autocast(device_type=u_pos.device.type, enabled=False):
        up = u_pos.float()
        proj = (up * v).sum(dim=-1, keepdim=True) * v
        u_orth = (proj if mode_id == 1 else (up - proj)).to(u_pos.dtype)
    z_a = F.rms_norm(u_orth, (u_orth.shape[-1],), attn_norm_w.to(u_orth.dtype), float(eps))
    return u_orth, z_a


def scorpion_mlp_norm_delta_cat_torch(
    h: torch.Tensor, h_sync: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    zm = F.rms_norm(h, (h.shape[-1],), norm_w.to(h.dtype), float(eps))
    d = h - h_sync
    dl = (d.float() * torch.rsqrt(d.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(h.dtype)
    return zm, torch.cat((zm, dl), dim=-1)


def scorpion_moe_permute_torch(
    z_flat: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return reference.scorpion_moe_permute_ref(z_flat, idx, n_experts)


def scorpion_swiglu_interleaved_torch(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


def scorpion_moe_unpermute_add_torch(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    sorted_tok: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor | None = None,
) -> torch.Tensor:
    return reference.scorpion_moe_unpermute_add_ref(
        sorted_out, weights, tok_to_sorted, sorted_tok, h_resid, y_shared
    )


def scorpion_referee_rms_cat_torch(u_pos: torch.Tensor, u_neg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return reference.scorpion_referee_rms_cat_ref(u_pos, u_neg, eps=eps)


def scorpion_referee_merge_delta_torch(
    gate_raw: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor, u_m: torch.Tensor, veto: bool = False
) -> torch.Tensor:
    return reference.scorpion_referee_merge_delta_ref(gate_raw, u_pos, u_neg, u_m, veto=veto)


def scorpion_lane_pool_torch(
    lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return reference.scorpion_lane_pool_ref(lanes, w_ro, b_ro, eps=eps)


def scorpion_belief_probe_orth_decode_torch(
    u_pos: torch.Tensor,
    final_norm_w: torch.Tensor,
    tok_emb_w: torch.Tensor,
    sk_attn_norm_w: torch.Tensor,
    mode_id: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return reference.scorpion_belief_probe_orth_decode_ref(
        u_pos, final_norm_w, tok_emb_w, sk_attn_norm_w, mode_id=mode_id, eps=eps
    )


def scorpion_skeptic_moe_decode_torch(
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
    return reference.scorpion_skeptic_moe_decode_ref(
        e_neg, h_sync, mlp_norm_w, router_w, lb_bias, r_gate, r_up, r_down, frozen_e=frozen_e, eps=eps
    )


def scorpion_referee_decode_torch(
    u_pos: torch.Tensor,
    u_neg: torch.Tensor,
    u_m: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    veto: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    return reference.scorpion_referee_decode_ref(u_pos, u_neg, u_m, w_down, w_up, b_up, veto=veto, eps=eps)
