"""Blackwell (sm_120) single-warp fused FiLM + SwiGLU CUDA op for Kestrel-25M."""

from __future__ import annotations

from pathlib import Path

import torch

from models.kestrel25.kernels.reference import MODE_NORMAL, film_swiglu_ref
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "film_swiglu.cu")


def _ext():
    return load_cuda_extension("hula_kestrel_film_swiglu_v2", (_SRC,))


@torch.library.custom_op("hula::kestrel_film_swiglu_fwd", mutates_args=())
def _film_swiglu_fwd_op(
    gate: torch.Tensor,
    up: torch.Tensor,
    codes: torch.Tensor,
    s_prior: torch.Tensor,
    gain_shift: torch.Tensor,
    gain_scale: torch.Tensor,
    eps: float,
    mode_id: int,
) -> torch.Tensor:
    return _ext().film_swiglu_fwd(gate, up, codes, s_prior, gain_shift, gain_scale, eps, mode_id)


@_film_swiglu_fwd_op.register_fake
def _film_swiglu_fwd_fake(
    gate: torch.Tensor,
    up: torch.Tensor,
    codes: torch.Tensor,
    s_prior: torch.Tensor,
    gain_shift: torch.Tensor,
    gain_scale: torch.Tensor,
    eps: float,
    mode_id: int,
) -> torch.Tensor:
    return torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)


@torch.library.custom_op("hula::kestrel_film_swiglu_bwd", mutates_args=())
def _film_swiglu_bwd_op(
    gate: torch.Tensor,
    up: torch.Tensor,
    codes: torch.Tensor,
    s_prior: torch.Tensor,
    gain_shift: torch.Tensor,
    gain_scale: torch.Tensor,
    d_act: torch.Tensor,
    eps: float,
    mode_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().film_swiglu_bwd(gate, up, codes, s_prior, gain_shift, gain_scale, d_act, eps, mode_id)
    return out[0], out[1], out[2], out[3], out[4], out[5]


@_film_swiglu_bwd_op.register_fake
def _film_swiglu_bwd_fake(
    gate: torch.Tensor,
    up: torch.Tensor,
    codes: torch.Tensor,
    s_prior: torch.Tensor,
    gain_shift: torch.Tensor,
    gain_scale: torch.Tensor,
    d_act: torch.Tensor,
    eps: float,
    mode_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(gate.shape, dtype=gate.dtype, device=gate.device),
        torch.empty(up.shape, dtype=up.dtype, device=up.device),
        torch.empty_like(codes),
        torch.empty_like(s_prior),
        torch.empty_like(gain_shift),
        torch.empty_like(gain_scale),
    )


def _setup_ctx(ctx, inputs, output):
    gate, up, codes, s_prior, gain_shift, gain_scale, eps, mode_id = inputs
    ctx.save_for_backward(gate, up, codes, s_prior, gain_shift, gain_scale)
    ctx.eps = float(eps)
    ctx.mode_id = int(mode_id)


def _bwd(ctx, d_act):
    gate, up, codes, s_prior, gain_shift, gain_scale = ctx.saved_tensors
    if d_act is None:
        return None, None, None, None, None, None, None, None
    d_gate, d_up, d_codes, d_sp, d_gs, d_gc = _film_swiglu_bwd_op(
        gate, up, codes, s_prior, gain_shift, gain_scale, d_act.to(gate.dtype), ctx.eps, ctx.mode_id
    )
    return d_gate, d_up, d_codes, d_sp, d_gs, d_gc, None, None


_film_swiglu_fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)


def film_swiglu_custom(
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
    if (
        (not gate.is_cuda)
        or gate.shape[-1] != 512
        or codes.shape[1:] != (4, 8, 64)
        or gate.dtype not in (torch.bfloat16, torch.float32)
        or up.dtype != gate.dtype
        or codes.dtype not in (torch.bfloat16, torch.float32)
    ):
        return film_swiglu_ref(
            gate, up, codes, s_prior, gain_shift, gain_scale, eps=eps, mode_id=mode_id
        )

    n = gate.shape[0]
    g2 = gate if (gate.ndim == 2 and gate.stride(1) == 1) else gate.reshape(n, 512)
    u2 = up if (up.ndim == 2 and up.stride(1) == 1) else up.reshape(n, 512)
    c4 = codes.reshape(n, 4, 8, 64)
    sp2 = s_prior.float().reshape(n, 4)
    gs1 = gain_shift.float().reshape(8)
    gc1 = gain_scale.float().reshape(8)

    if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
        return _ext().film_swiglu_fwd(g2, u2, c4, sp2, gs1, gc1, float(eps), int(mode_id))
    return _film_swiglu_fwd_op(g2, u2, c4, sp2, gs1, gc1, float(eps), int(mode_id))
