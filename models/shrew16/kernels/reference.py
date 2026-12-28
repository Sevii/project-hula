"""Pure FP32 ground-truth reference implementation for Shrew-16M micro-MoE decode."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def micro_moe_decode_ref(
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
    """Exact FP32 oracle for shared + top-k routed micro-MoE SwiGLU.

    Shapes:
      z:       [N, D]
      idx:     [N, K] (int64 expert IDs in 0..E-1)
      weights: [N, K] (routing weights)
      sh_*:    [F_e, D] / [F_e, D] / [D, F_e]
      r_*:     [E, F_e, D] / [E, F_e, D] / [E, D, F_e]
    """
    orig_dtype = z.dtype
    zf = z.float()
    wf = weights.float()
    sg, su, sd = sh_gate.float(), sh_up.float(), sh_down.float()
    rg, ru, rd = r_gate.float(), r_up.float(), r_down.float()

    y_sh = F.linear(F.silu(F.linear(zf, sg)) * F.linear(zf, su), sd)

    n_tok, k = idx.shape
    y_rt = torch.zeros_like(zf)
    for n in range(n_tok):
        zn = zf[n]
        acc = torch.zeros_like(zn)
        for j in range(k):
            e = int(idx[n, j].item())
            act = F.silu(F.linear(zn, rg[e])) * F.linear(zn, ru[e])
            acc = acc + wf[n, j] * F.linear(act, rd[e])
        y_rt[n] = acc

    return (y_sh + y_rt).to(orig_dtype)
