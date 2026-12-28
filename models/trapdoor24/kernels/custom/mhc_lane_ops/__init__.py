"""Fused Blackwell (sm_120) CUDA kernels for Trapdoor24 4-lane mHC scatter+combine and mix+writeback."""

from __future__ import annotations

from pathlib import Path

import torch

from models.trapdoor24.kernels.torch_ops import mhc_mix_writeback_torch, mhc_scatter_combine_torch
from shared.kernels.cuda_loader import load_cuda_extension
from shared.kernels.registry import register_custom_kernel

_SRC = str(Path(__file__).resolve().parent / "mhc_lane_ops.cu")


def _ext():
    return load_cuda_extension("hula_trapdoor24_mhc_lane_ops", (_SRC,))


# ---------------- Op 1: mhc_scatter_combine ----------------

@torch.library.custom_op("hula::trapdoor24_mhc_scatter_combine_fwd", mutates_args=())
def _scatter_combine_fwd_op(
    lanes: torch.Tensor, d_attn: torch.Tensor, beta_a: torch.Tensor, alpha_m: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = _ext().scatter_combine_fwd(lanes, d_attn, beta_a, alpha_m)
    return out[0], out[1]


@_scatter_combine_fwd_op.register_fake
def _scatter_combine_fwd_fake(
    lanes: torch.Tensor, d_attn: torch.Tensor, beta_a: torch.Tensor, alpha_m: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(lanes), torch.empty_like(d_attn)


@torch.library.custom_op("hula::trapdoor24_mhc_scatter_combine_bwd", mutates_args=())
def _scatter_combine_bwd_op(
    lanes: torch.Tensor,
    d_attn: torch.Tensor,
    beta_a: torch.Tensor,
    alpha_m: torch.Tensor,
    d_lanes_mid: torch.Tensor,
    d_u_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().scatter_combine_bwd(lanes, d_attn, beta_a, alpha_m, d_lanes_mid, d_u_m)
    return out[0], out[1], out[2], out[3]


@_scatter_combine_bwd_op.register_fake
def _scatter_combine_bwd_fake(
    lanes: torch.Tensor,
    d_attn: torch.Tensor,
    beta_a: torch.Tensor,
    alpha_m: torch.Tensor,
    d_lanes_mid: torch.Tensor,
    d_u_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(lanes), torch.empty_like(d_attn), torch.empty_like(beta_a), torch.empty_like(alpha_m)


def _sc_setup(ctx, inputs, output):
    lanes, d_attn, beta_a, alpha_m = inputs
    ctx.save_for_backward(lanes, d_attn, beta_a, alpha_m)


def _sc_bwd(ctx, d_lanes_mid, d_u_m):
    lanes, d_attn, beta_a, alpha_m = ctx.saved_tensors
    if d_lanes_mid is None:
        d_lanes_mid = torch.zeros_like(lanes)
    if d_u_m is None:
        d_u_m = torch.zeros_like(d_attn)
    return _scatter_combine_bwd_op(
        lanes, d_attn, beta_a, alpha_m, d_lanes_mid.to(lanes.dtype), d_u_m.to(d_attn.dtype)
    )


_scatter_combine_fwd_op.register_autograd(_sc_bwd, setup_context=_sc_setup)


def mhc_scatter_combine_custom(
    lanes: torch.Tensor,
    d_attn: torch.Tensor,
    beta_a: torch.Tensor,
    alpha_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (not lanes.is_cuda) or lanes.shape[-2] != 4 or lanes.dtype not in (torch.bfloat16, torch.float32):
        return mhc_scatter_combine_torch(lanes, d_attn, beta_a, alpha_m)

    lead = lanes.shape[:-2]
    d = lanes.shape[-1]
    n = lanes.numel() // (4 * d)
    target_dtype = (
        torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else lanes.dtype
    )
    if target_dtype not in (torch.bfloat16, torch.float32):
        return mhc_scatter_combine_torch(lanes, d_attn, beta_a, alpha_m)

    l3 = lanes.to(target_dtype).reshape(n, 4, d)
    da2 = d_attn.to(target_dtype).reshape(n, d)
    ba2 = beta_a.float().reshape(n, 4)
    am2 = alpha_m.float().reshape(n, 4)

    if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
        lm, um = _ext().scatter_combine_fwd(l3, da2, ba2, am2)
    else:
        lm, um = _scatter_combine_fwd_op(l3, da2, ba2, am2)
    return lm.view(*lead, 4, d), um.view(*lead, d)


# ---------------- Op 2: mhc_mix_writeback ----------------

@torch.library.custom_op("hula::trapdoor24_mhc_mix_writeback_fwd", mutates_args=())
def _mix_writeback_fwd_op(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
) -> torch.Tensor:
    return _ext().mix_writeback_fwd(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)


@_mix_writeback_fwd_op.register_fake
def _mix_writeback_fwd_fake(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(lanes_mid)


@torch.library.custom_op("hula::trapdoor24_mhc_mix_writeback_bwd", mutates_args=())
def _mix_writeback_bwd_op(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
    d_l_next: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _ext().mix_writeback_bwd(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m, d_l_next)
    return out[0], out[1], out[2], out[3], out[4], out[5]


@_mix_writeback_bwd_op.register_fake
def _mix_writeback_bwd_fake(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
    d_l_next: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(lanes_mid),
        torch.empty_like(m_mat),
        torch.empty_like(h_sync),
        torch.empty_like(d_moe),
        torch.empty_like(gamma),
        torch.empty_like(beta_m),
    )


def _mw_setup(ctx, inputs, output):
    lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m = inputs
    ctx.save_for_backward(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)


def _mw_bwd(ctx, d_l_next):
    lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m = ctx.saved_tensors
    if d_l_next is None:
        return (None,) * 6
    return _mix_writeback_bwd_op(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m, d_l_next.to(lanes_mid.dtype))


_mix_writeback_fwd_op.register_autograd(_mw_bwd, setup_context=_mw_setup)


def mhc_mix_writeback_custom(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
) -> torch.Tensor:
    if (not lanes_mid.is_cuda) or lanes_mid.shape[-2] != 4 or lanes_mid.dtype not in (torch.bfloat16, torch.float32):
        return mhc_mix_writeback_torch(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)

    lead = lanes_mid.shape[:-2]
    d = lanes_mid.shape[-1]
    n = lanes_mid.numel() // (4 * d)
    target_dtype = (
        torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else lanes_mid.dtype
    )
    if target_dtype not in (torch.bfloat16, torch.float32):
        return mhc_mix_writeback_torch(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)

    lm3 = lanes_mid.to(target_dtype).reshape(n, 4, d)
    m3 = m_mat.float().reshape(n, 4, 4)
    hs2 = h_sync.to(target_dtype).reshape(n, d)
    dm2 = d_moe.to(target_dtype).reshape(n, d)
    g2 = gamma.float().reshape(n, 4)
    bm2 = beta_m.float().reshape(n, 4)

    if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
        out = _ext().mix_writeback_fwd(lm3, m3, hs2, dm2, g2, bm2)
    else:
        out = _mix_writeback_fwd_op(lm3, m3, hs2, dm2, g2, bm2)
    return out.view(*lead, 4, d)


register_custom_kernel("trapdoor_mhc_scatter_combine", mhc_scatter_combine_custom)
register_custom_kernel("trapdoor_mhc_mix_writeback", mhc_mix_writeback_custom)
