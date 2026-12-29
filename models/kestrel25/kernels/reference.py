"""Exact PyTorch reference for Kestrel-25M gate-basis FiLM + SwiGLU operator."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.trapdoor24.model import parameter_free_rms

MODE_NORMAL = 0
MODE_UNIFORM_P = 1
MODE_DISABLE = 2
MODE_DECOUPLED_ADD = 3
MODE_DECOUPLED_MULT = 4
MODE_UNIFORM_MULT = 5
MODE_COUPLED_MULT = 6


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
        gate: [N, d_ff] (bf16 or fp32)
        up: [N, d_ff] (same dtype as gate)
        codes: [N, top_k, n_groups, group_size] (bf16 or fp32)
        s_prior: [N, top_k] (fp32)
        gain_shift: [n_groups] (fp32)
        gain_scale: [n_groups] (fp32)
        eps: RMSNorm epsilon (1e-6)
        mode_id:
            0=normal (coupled additive shift + mult scale)
            1=uniform_p (uniform additive shift + mult scale)
            2=disable_conditioning (SiLU(gate) * up)
            3=decoupled_add (gate-driven shift + up-driven scale)
            4=decoupled_mult (zero-preserving mult gate + mult up, decoupled p_g / p_u)
            5=uniform_mult (uniform zero-preserving mult gate + mult up)
            6=coupled_mult (coupled gate-driven mult gate + mult up)
    Returns:
        act: [N, d_ff] in gate.dtype
    """
    if mode_id == MODE_DISABLE:
        return F.silu(gate) * up
    if mode_id < 0 or mode_id > MODE_COUPLED_MULT:
        raise ValueError(f"Unsupported film_swiglu mode_id={mode_id}")

    n, d_ff = gate.shape
    n_groups = gain_shift.shape[0]
    group_size = d_ff // n_groups
    top_k = codes.shape[1]
    is_uniform = mode_id in (MODE_UNIFORM_P, MODE_UNIFORM_MULT)
    is_decoupled = mode_id in (MODE_DECOUPLED_ADD, MODE_DECOUPLED_MULT)
    is_mult = mode_id in (MODE_DECOUPLED_MULT, MODE_UNIFORM_MULT, MODE_COUPLED_MULT)

    with torch.autocast(device_type=gate.device.type, enabled=False):
        # Reuse each FP32 value so autograd sums all gradient paths before rounding to BF16.
        gate_f, up_f, codes_f = gate.float(), up.float(), codes.float()
        prior_f = s_prior.float().unsqueeze(-1)
        inv_sqrt_g = 1.0 / math.sqrt(float(group_size))

        if is_uniform:
            p_g = torch.full(
                (n, top_k, n_groups),
                1.0 / float(top_k),
                dtype=torch.float32,
                device=gate.device,
            )
            p_u = p_g
        else:
            g_hat = parameter_free_rms(gate_f.reshape(n, n_groups, group_size), eps)
            dots_g = torch.einsum("ngd,nkgd->nkg", g_hat, codes_f) * inv_sqrt_g
            p_g = F.softmax(prior_f + dots_g, dim=1)
            if is_decoupled:
                u_hat = parameter_free_rms(up_f.reshape(n, n_groups, group_size), eps)
                dots_u = torch.einsum("ngd,nkgd->nkg", u_hat, codes_f) * inv_sqrt_g
                p_u = F.softmax(prior_f + dots_u, dim=1)
            else:
                p_u = p_g

        mix_g = torch.einsum("nkg,nkgd->ngd", p_g, codes_f)
        mix_u = torch.einsum("nkg,nkgd->ngd", p_u, codes_f) if is_decoupled else mix_g

        gs = gain_shift.float().view(1, n_groups, 1)
        gc = gain_scale.float().view(1, n_groups, 1)
        if is_mult:
            gate_mod = gate_f * (1.0 + (gs * mix_g).reshape(n, d_ff))
        else:
            gate_mod = gate_f + (gs * mix_g).reshape(n, d_ff)
        scale = (1.0 + gc * mix_u).reshape(n, d_ff)
        act_f = F.silu(gate_mod) * (up_f * scale)
    return act_f.to(gate.dtype)
