"""Blackwell (sm_120) CUDA bindings and custom_ops for Osprey-50M ROLM & Gear B decode."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import torch

from models.osprey50.cache import chunk_partition
from models.osprey50.kernels.torch_ops import (
    osprey_compare_raptor_decode_torch,
    osprey_rolm_refresh_torch,
    osprey_rolm_route_torch,
)
from shared.kernels.cuda_loader import load_cuda_extension

_SRC = str(Path(__file__).resolve().parent / "rolm_ops.cu")


def _ext():
    return load_cuda_extension("hula_osprey50_rolm_ops_v4", (_SRC,))


@torch.library.custom_op("hula::osprey_rolm_refresh_fwd", mutates_args=())
def _rolm_refresh_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    header: int,
    tail: int,
    max_chunks: int,
    save_summary: bool,
    summary_fp16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = _ext().rolm_refresh_fwd(q, k, v, header, tail, max_chunks, save_summary, summary_fp16)
    return res[0], res[1], res[2], res[3], res[4]


@_rolm_refresh_fwd_op.register_fake
def _rolm_refresh_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    header: int,
    tail: int,
    max_chunks: int,
    save_summary: bool,
    summary_fp16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del v
    b, h_q, d = q.shape
    t = k.shape[2]
    _, n_chunks = chunk_partition(t, header, tail, max_chunks)
    sum_dtype = torch.float16 if summary_fp16 else torch.float32
    q0_dtype = torch.bfloat16 if summary_fp16 else torch.float32
    out = torch.empty_like(q)
    m0 = torch.empty((b, h_q, n_chunks), device=q.device, dtype=torch.float32)
    if save_summary:
        q0 = torch.empty((b, h_q, d), device=q.device, dtype=q0_dtype)
        v0 = torch.empty((b, h_q, n_chunks, d), device=q.device, dtype=sum_dtype)
        g0 = torch.empty((b, h_q, n_chunks, d), device=q.device, dtype=sum_dtype)
    else:
        q0 = torch.empty((0,), device=q.device, dtype=q.dtype)
        v0 = torch.empty((0,), device=q.device, dtype=sum_dtype)
        g0 = torch.empty((0,), device=q.device, dtype=sum_dtype)
    return out, q0, m0, v0, g0


@torch.library.custom_op("hula::osprey_rolm_route_fwd", mutates_args=())
def _rolm_route_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q0: torch.Tensor,
    m0: torch.Tensor,
    v0: torch.Tensor,
    g0: torch.Tensor,
    header: int,
    tail: int,
    max_chunks: int,
    frozen_reuse: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    res = _ext().rolm_route_fwd(q, k, v, q0, m0, v0, g0, header, tail, max_chunks, frozen_reuse)
    return res[0], res[1]


@_rolm_route_fwd_op.register_fake
def _rolm_route_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q0: torch.Tensor,
    m0: torch.Tensor,
    v0: torch.Tensor,
    g0: torch.Tensor,
    header: int,
    tail: int,
    max_chunks: int,
    frozen_reuse: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del k, v, q0, m0, v0, g0, header, tail, max_chunks, frozen_reuse
    return torch.empty_like(q), torch.empty((q.shape[0], q.shape[1]), device=q.device, dtype=torch.int64)


@torch.library.custom_op("hula::osprey_compare_raptor_decode_fwd", mutates_args=())
def _compare_raptor_decode_fwd_op(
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
    return _ext().osprey_compare_raptor_decode_fwd(
        lanes, diff_in, ctx_in, write_w, idx, moe_w, d_gate, d_up, d_down, r_gate, r_up, r_down
    )


@_compare_raptor_decode_fwd_op.register_fake
def _compare_raptor_decode_fwd_fake(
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
    del diff_in, ctx_in, write_w, idx, moe_w, d_gate, d_up, d_down, r_gate, r_up, r_down
    return torch.empty_like(lanes)


def osprey_rolm_refresh_custom(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    header: int = 128,
    tail: int = 256,
    max_chunks: int = 128,
    save_summary: bool = True,
    summary_fp16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if (
        not q.is_cuda
        or q.shape[-1] != 64
        or max_chunks > 256
        or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or (not save_summary)
    ):
        return osprey_rolm_refresh_torch(
            q,
            k,
            v,
            header=header,
            tail=tail,
            max_chunks=max_chunks,
            save_summary=save_summary,
            summary_fp16=summary_fp16,
        )
    out, q0, m0, v0, g0 = _rolm_refresh_fwd_op(
        q, k, v, int(header), int(tail), int(max_chunks), bool(save_summary), bool(summary_fp16)
    )
    if not save_summary:
        return out, None, None, None, None
    return out, q0, m0, v0, g0


def osprey_rolm_route_custom(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not q.is_cuda
        or q.shape[-1] != 64
        or max_chunks > 256
        or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        return osprey_rolm_route_torch(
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
    return _rolm_route_fwd_op(
        q,
        k,
        v,
        q0,
        m0.float(),
        v0,
        g0,
        int(header),
        int(tail),
        int(max_chunks),
        bool(frozen_reuse),
    )


@cache
def _gpu_has_64_sms(device_index: int) -> bool:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count) >= 64


def osprey_compare_raptor_decode_custom(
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
    if (
        not lanes.is_cuda
        or not _gpu_has_64_sms(lanes.device.index or 0)
        or lanes.numel() != 4 * 512
        or diff_in.numel() != 512
        or idx.numel() != 2
        or d_gate.shape != (512, 512)
        or r_gate.shape[1:] != (256, 512)
        or lanes.dtype not in (torch.bfloat16, torch.float32)
        or d_gate.dtype not in (torch.bfloat16, torch.float32)
        or (lanes.dtype == torch.float32 and d_gate.dtype == torch.bfloat16)
    ):
        return osprey_compare_raptor_decode_torch(
            lanes, diff_in, ctx_in, write_w, idx, moe_w, d_gate, d_up, d_down, r_gate, r_up, r_down
        )
    return _compare_raptor_decode_fwd_op(
        lanes, diff_in, ctx_in, write_w, idx, moe_w, d_gate, d_up, d_down, r_gate, r_up, r_down
    )
