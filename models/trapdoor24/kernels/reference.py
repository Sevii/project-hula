"""Pure FP32-math PyTorch ground-truth reference oracles for Trapdoor Spider (`trapdoor24`) ops."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sinkhorn_4x4_ref(logits: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """Exact FP32 Sinkhorn-Knopp on `[..., K, K]` returning FP32 doubly-stochastic matrices."""
    x = logits.float()
    x = x - x.amax(dim=(-2, -1), keepdim=True)
    p = torch.exp(x)
    for _ in range(iters):
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-8)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-8)
    return p


def mhc_scatter_combine_ref(
    lanes: torch.Tensor,
    d_attn: torch.Tensor,
    beta_a: torch.Tensor,
    alpha_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 reference for `lanes_mid = lanes + beta_a * d_attn` and `u_m = sum_k(alpha_m * lanes_mid)`."""
    orig_dtype = lanes.dtype
    lanes_mid = (lanes.float() + beta_a.float().unsqueeze(-1) * d_attn.float().unsqueeze(-2)).to(orig_dtype)
    u_m = (lanes_mid.float() * alpha_m.float().unsqueeze(-1)).sum(dim=-2).to(orig_dtype)
    return lanes_mid, u_m


def mhc_mix_writeback_ref(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
) -> torch.Tensor:
    """FP32 reference for `l_next = (1 - gamma) * (M @ lanes_mid) + gamma * h_sync + beta_m * d_moe`."""
    orig_dtype = lanes_mid.dtype
    l_mix = torch.matmul(m_mat.float(), lanes_mid.float())
    g = gamma.float().unsqueeze(-1)
    bm = beta_m.float().unsqueeze(-1)
    l_next = (1.0 - g) * l_mix + g * h_sync.float().unsqueeze(-2) + bm * d_moe.float().unsqueeze(-2)
    return l_next.to(orig_dtype)


def trapdoor_moe_decode_ref(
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
    """Exact FP32 reference for 1-shared + top-K routed SwiGLU micro-MoE (`z: [N, D]`)."""
    orig_dtype = z.dtype
    zf = z.float()
    wf = weights.float()
    y_sh = F.linear(F.silu(F.linear(zf, sh_gate.float())) * F.linear(zf, sh_up.float()), sh_down.float())
    n_tok, k = idx.shape
    y_rt = torch.zeros_like(y_sh)
    for n in range(n_tok):
        for j in range(k):
            e = int(idx[n, j].item())
            g = F.linear(zf[n : n + 1], r_gate[e].float())
            u = F.linear(zf[n : n + 1], r_up[e].float())
            o = F.linear(F.silu(g) * u, r_down[e].float())
            y_rt[n] += wf[n, j] * o[0]
    return (y_sh + y_rt).to(orig_dtype)
