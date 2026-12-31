"""Osprey-50M operator registry (ROLM refresh & route: ref / torch / custom CUDA)."""

from __future__ import annotations

import torch

from models.osprey50.kernels import reference, torch_ops
from models.osprey50.kernels.custom.rolm_ops import (
    osprey_rolm_refresh_custom,
    osprey_rolm_route_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op(
    "osprey_rolm_refresh",
    reference.osprey_rolm_refresh_ref,
    torch_ops.osprey_rolm_refresh_torch,
)
register_op(
    "osprey_rolm_route",
    reference.osprey_rolm_route_ref,
    torch_ops.osprey_rolm_route_torch,
)


def _rolm_refresh_dispatch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    header: int = 128,
    tail: int = 256,
    max_chunks: int = 128,
    save_summary: bool = True,
    summary_fp16: bool = True,
):
    if q.is_cuda:
        return osprey_rolm_refresh_custom(
            q,
            k,
            v,
            header=header,
            tail=tail,
            max_chunks=max_chunks,
            save_summary=save_summary,
            summary_fp16=summary_fp16,
        )
    return torch_ops.osprey_rolm_refresh_torch(
        q,
        k,
        v,
        header=header,
        tail=tail,
        max_chunks=max_chunks,
        save_summary=save_summary,
        summary_fp16=summary_fp16,
    )


def _rolm_route_dispatch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q0: torch.Tensor,
    m0: torch.Tensor,
    v0: torch.Tensor,
    g0: torch.Tensor,
    *,
    header: int = 128,
    tail: int = 256,
    max_chunks: int = 128,
    frozen_reuse: bool = False,
):
    if q.is_cuda:
        return osprey_rolm_route_custom(
            q,
            k,
            v,
            q0,
            m0,
            v0,
            g0,
            header=header,
            tail=tail,
            max_chunks=max_chunks,
            frozen_reuse=frozen_reuse,
        )
    return torch_ops.osprey_rolm_route_torch(
        q,
        k,
        v,
        q0,
        m0,
        v0,
        g0,
        header=header,
        tail=tail,
        max_chunks=max_chunks,
        frozen_reuse=frozen_reuse,
    )


register_custom_kernel("osprey_rolm_refresh", _rolm_refresh_dispatch)
register_custom_kernel("osprey_rolm_route", _rolm_route_dispatch)
