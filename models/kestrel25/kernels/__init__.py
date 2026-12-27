"""Kestrel-25M operator registry and Blackwell (sm_120) fused single-warp FiLM + SwiGLU CUDA kernel."""

from __future__ import annotations

import torch

from models.kestrel25.kernels import reference
from models.kestrel25.kernels.custom.film_swiglu import (
    film_swiglu_custom as _film_swiglu_cuda,
)
from shared.kernels.registry import register_custom_kernel, register_op


def film_swiglu_dispatch(
    gate: torch.Tensor,
    up: torch.Tensor,
    codes: torch.Tensor,
    s_prior: torch.Tensor,
    gain_shift: torch.Tensor,
    gain_scale: torch.Tensor,
    *,
    eps: float = 1e-6,
    mode_id: int = reference.MODE_NORMAL,
) -> torch.Tensor:
    if gate.is_cuda:
        return _film_swiglu_cuda(
            gate, up, codes, s_prior, gain_shift, gain_scale, eps=eps, mode_id=mode_id
        )
    return reference.film_swiglu_ref(
        gate, up, codes, s_prior, gain_shift, gain_scale, eps=eps, mode_id=mode_id
    )


register_op("kestrel_film_swiglu", reference.film_swiglu_ref, reference.film_swiglu_ref)
register_custom_kernel("kestrel_film_swiglu", film_swiglu_dispatch)
