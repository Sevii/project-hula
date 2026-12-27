"""Exact PyTorch reference for Kestrel-25M gate-basis FiLM + SwiGLU operator."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.trapdoor24.model import parameter_free_rms

MODE_NORMAL = 0
MODE_UNIFORM_P = 1
MODE_DISABLE = 2


def film_swiglu_ref(
    gate: torch.Tensor,
    up: torch.Tensor,
    codes: torch.Tensor,
    s_prior: torch.Tensor,
    gain_shift: torch.Tensor,
    gain_scale: torch.Tensor,
    *,
    eps: float = 1e-6,
    mode_id: int = MODE_NORMAL,
) -> torch.Tensor:
    """Reference for fused FiLM + SwiGLU with FP32 intermediates and a single output cast.

    Args:
        gate: [N, 512] (bf16 or fp32)
        up: [N, 512] (same dtype as gate)
        codes: [N, 4, 8, 64] (bf16 or fp32)
        s_prior: [N, 4] (fp32)
        gain_shift: [8] (fp32)
        gain_scale: [8] (fp32)
        eps: RMSNorm epsilon (1e-6)
        mode_id: 0=normal, 1=uniform_p, 2=disable_conditioning
    Returns:
        act: [N, 512] in gate.dtype
    """
    if mode_id == MODE_DISABLE:
        return F.silu(gate) * up

    n, d_ff = gate.shape
    n_groups = gain_shift.shape[0]
    group_size = d_ff // n_groups
    top_k = codes.shape[1]

    with torch.autocast(device_type=gate.device.type, enabled=False):
        # Reuse each FP32 value so autograd sums both gradient paths before rounding to BF16.
        gate_f, codes_f = gate.float(), codes.float()
        g_hat = parameter_free_rms(gate_f.reshape(n, n_groups, group_size), eps)
        dots = torch.einsum("ngd,nkgd->nkg", g_hat, codes_f) / math.sqrt(float(group_size))
        logits = s_prior.float().unsqueeze(-1) + dots
        if mode_id == MODE_UNIFORM_P:
            p = torch.full_like(logits, 1.0 / float(top_k))
        else:
            p = F.softmax(logits, dim=1)
        mix = torch.einsum("nkg,nkgd->ngd", p, codes_f)
        shift = (gain_shift.float().view(1, n_groups, 1) * mix).reshape(n, d_ff)
        scale = (1.0 + gain_scale.float().view(1, n_groups, 1) * mix).reshape(n, d_ff)
        act_f = F.silu(gate_f + shift) * (up.float() * scale)
    return act_f.to(gate.dtype)
