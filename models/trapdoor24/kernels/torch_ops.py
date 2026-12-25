"""Fast PyTorch baseline implementations for Trapdoor Spider (`trapdoor24`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.trapdoor24.kernels.reference import (
    mhc_scatter_combine_ref,
    sinkhorn_4x4_ref,
)


def sinkhorn_4x4_torch(logits: torch.Tensor, iters: int = 12) -> torch.Tensor:
    return sinkhorn_4x4_ref(logits, iters=iters)


def mhc_scatter_combine_torch(
    lanes: torch.Tensor,
    d_attn: torch.Tensor,
    beta_a: torch.Tensor,
    alpha_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return mhc_scatter_combine_ref(lanes, d_attn, beta_a, alpha_m)


def mhc_mix_writeback_torch(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
) -> torch.Tensor:
    orig_dtype = lanes_mid.dtype
    l_mix = torch.matmul(m_mat.to(orig_dtype), lanes_mid)
    g = gamma.float().unsqueeze(-1)
    bm = beta_m.float().unsqueeze(-1)
    l_next = (1.0 - g) * l_mix.float() + g * h_sync.float().unsqueeze(-2) + bm * d_moe.float().unsqueeze(-2)
    return l_next.to(orig_dtype)


def trapdoor_moe_decode_torch(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    """Vectorized PyTorch decode baseline for Trapdoor24 micro-MoE (`z: [N, D]`)."""
    y_sh = F.linear(
        F.silu(F.linear(z, sh_gate.to(z.dtype))) * F.linear(z, sh_up.to(z.dtype)),
        sh_down.to(z.dtype),
    )
    n_tok, d = z.shape
    k = idx.shape[1]
    flat_idx = idx.reshape(-1)
    z_rep = z.unsqueeze(1).expand(n_tok, k, d).reshape(n_tok * k, d, 1)
    g_k = torch.bmm(r_gate.index_select(0, flat_idx).to(z.dtype), z_rep).squeeze(-1)
    u_k = torch.bmm(r_up.index_select(0, flat_idx).to(z.dtype), z_rep).squeeze(-1)
    act_k = F.silu(g_k) * u_k
    out_k = torch.bmm(r_down.index_select(0, flat_idx).to(z.dtype), act_k.unsqueeze(-1)).squeeze(-1)
    y_rt = (out_k.view(n_tok, k, d) * weights.unsqueeze(-1).to(out_k.dtype)).sum(dim=1)
    return y_sh + y_rt
