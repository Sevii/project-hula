"""Osprey-50M operator registry (ROLM refresh/route + Gear B 1-wave decode: ref / torch / custom CUDA)."""

from __future__ import annotations

import torch

from models.osprey50.kernels import reference, torch_ops
from models.osprey50.kernels.custom.rolm_ops import (
    osprey_compare_raptor_decode_custom,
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
register_op(
    "osprey_compare_raptor_decode",
    reference.osprey_compare_raptor_decode_ref,
    torch_ops.osprey_compare_raptor_decode_torch,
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


def _compare_raptor_decode_dispatch(
    lanes: torch.Tensor,
    diff_in: torch.Tensor,
    ctx_in: torch.Tensor,
    write_w: torch.Tensor,
    idx: torch.Tensor,
    moe_w: torch.Tensor,
    d_gate: torch.Tensor,
    d_up: torch.Tensor,
    d_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    if lanes.is_cuda:
        return osprey_compare_raptor_decode_custom(
            lanes, diff_in, ctx_in, write_w, idx, moe_w, d_gate, d_up, d_down, r_gate, r_up, r_down
        )
    return torch_ops.osprey_compare_raptor_decode_torch(
        lanes, diff_in, ctx_in, write_w, idx, moe_w, d_gate, d_up, d_down, r_gate, r_up, r_down
    )


register_custom_kernel("osprey_rolm_refresh", _rolm_refresh_dispatch)
register_custom_kernel("osprey_rolm_route", _rolm_route_dispatch)
register_custom_kernel("osprey_compare_raptor_decode", _compare_raptor_decode_dispatch)
