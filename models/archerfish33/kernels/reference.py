"""Pure FP32 reference implementations for Archerfish-33M custom operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from shared.blocks import apply_partial_rope_single


def archerfish_qnorm_partial_rope_pack_ref(
    q_in: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference FP32 PerHeadRMSNorm + Partial RoPE + `[B, T, P, H, D] -> [B*P, H, T, D]` pack."""
    b, t, p, h, d = q_in.shape
    qf = q_in.float()
    rstd = torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + eps)
    qn = qf * rstd * weight.float()
    q_bph = qn.permute(0, 2, 3, 1, 4).reshape(b * p, h, t, d)
    q_rot = apply_partial_rope_single(q_bph, cos.float(), sin.float(), rotary_dim)
    return q_rot.to(dtype=q_in.dtype)


def archerfish_rms_free_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference FP32 parameter-free RMSNorm: `x / sqrt(mean(x^2) + eps)`."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(dtype=x.dtype)


def archerfish_convex_anchor_blend_ref(
    h: torch.Tensor,
    anchor: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    """Reference FP32 broadcasted convex anchor blend: `(1 - sigmoid(g)) * h + sigmoid(g) * anchor[:, :, None, :]`."""
    gamma = torch.sigmoid(gate_logits.float())
    out = (1.0 - gamma) * h.float() + gamma * anchor.float().unsqueeze(2)
    return out.to(dtype=h.dtype)


def archerfish_smc_tournament_fork_ref(
    h_particles: torch.Tensor,
    delta_fork: torch.Tensor,
    f_logits: torch.Tensor,
    tau: float = 0.75,
    is_training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32 sequential soft-masking STE top-(P/2) fork-and-prune tournament."""
    b, t, p, d = h_particles.shape
    k_keep = p // 2
    h_f = h_particles.float()
    df_f = delta_fork.float()
    rem = f_logits.float()

    if is_training:
        t_rows: list[torch.Tensor] = []
        idx_rows: list[torch.Tensor] = []
        for _ in range(k_keep):
            p_soft = F.softmax(rem / float(tau), dim=-1)
            idx_k = rem.argmax(dim=-1)
            idx_rows.append(idx_k)
            p_hard = F.one_hot(idx_k, num_classes=p).to(p_soft.dtype)
            t_rows.append(p_hard + (p_soft - p_soft.detach()))
            rem = rem.masked_fill(p_hard.bool(), float("-inf"))
        topk_idx = torch.stack(idx_rows, dim=-1)
        t_parent = torch.stack(t_rows, dim=-2)
        parents = torch.einsum("btkp,btpd->btkd", t_parent, h_f)
        splits = torch.einsum("btkp,btpd->btkd", t_parent, df_f)
    else:
        idx_rows = []
        for _ in range(k_keep):
            idx_k = rem.argmax(dim=-1)
            idx_rows.append(idx_k)
            rem = rem.masked_fill(F.one_hot(idx_k, num_classes=p).bool(), float("-inf"))
        topk_idx = torch.stack(idx_rows, dim=-1)
        idx_exp = topk_idx.unsqueeze(-1).expand(b, t, k_keep, d)
        parents = h_f.gather(2, idx_exp)
        splits = df_f.gather(2, idx_exp)

    h_next = torch.cat((parents + splits, parents - splits), dim=2).to(dtype=h_particles.dtype)
    return h_next, topk_idx


def archerfish_particle_repel_attn_ref(
    h: torch.Tensor,
    q_r: torch.Tensor,
    k_r: torch.Tensor,
    v_r: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Reference FP32 cross-particle peer repulsion: `h - softmax(mask_diag(q_r @ k_r^T * scale)) @ v_r`."""
    p = h.shape[2]
    scores = torch.matmul(q_r.float(), k_r.float().transpose(-2, -1)) * float(scale)
    eye = torch.eye(p, dtype=torch.bool, device=h.device).view(1, 1, p, p)
    attn = F.softmax(scores.masked_fill(eye, float("-inf")), dim=-1)
    peer = torch.matmul(attn, v_r.float())
    return (h.float() - peer).to(dtype=h.dtype)


def archerfish_swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Reference FP32 SwiGLU: `silu(gate) * up`."""
    return (F.silu(gate.float()) * up.float()).to(dtype=gate.dtype)
