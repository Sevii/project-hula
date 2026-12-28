"""Fast PyTorch baseline for Shrew-16M micro-MoE decode (shared + top-k routed via bmm)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def micro_moe_decode_torch(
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
    """Vectorized PyTorch baseline using batched matmul over selected experts."""
    n_tok, d = z.shape
    k = idx.shape[1]

    y_sh = F.linear(F.silu(F.linear(z, sh_gate)) * F.linear(z, sh_up), sh_down)

    flat_idx = idx.reshape(-1)  # [N*K]
    z_rep = z.unsqueeze(1).expand(n_tok, k, d).reshape(n_tok * k, d, 1)  # [N*K, D, 1]

    wg = r_gate.index_select(0, flat_idx).to(z.dtype)  # [N*K, F_e, D]
    wu = r_up.index_select(0, flat_idx).to(z.dtype)
    wd = r_down.index_select(0, flat_idx).to(z.dtype)

    g = torch.bmm(wg, z_rep).squeeze(-1)
    u = torch.bmm(wu, z_rep).squeeze(-1)
    act = F.silu(g) * u
    out_k = torch.bmm(wd, act.unsqueeze(-1)).squeeze(-1).view(n_tok, k, d)
    y_rt = (out_k * weights.unsqueeze(-1).to(out_k.dtype)).sum(dim=1)
    return y_sh + y_rt
