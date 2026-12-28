"""Example custom CUDA kernel for Loop30: Fused Pre-RMSNorm + Scalar-Per-Token Gate.

Demonstrates the canonical pattern for DeepSeek 4.1 Flash and other LLM-generated kernels:
  1. Lazy compilation via `shared.kernels.cuda_loader.load_cuda_extension` (CUDA 13.2 + sm_120 + ninja)
  2. `torch.library.custom_op` + `register_fake` + `register_autograd` -> zero torch.compile graph breaks!
  3. Automatic dtype alignment under `torch.amp.autocast(dtype=torch.bfloat16)` (weights may be FP32 while x is BF16)
  4. Registration into `shared.kernels.registry` as `backend="custom"` for op `"rmsnorm_gate"`.
"""

from __future__ import annotations

from pathlib import Path

import torch

from shared.kernels.cuda_loader import load_cuda_extension
from shared.kernels.registry import register_custom_kernel

_SRC = str(Path(__file__).resolve().parent / "rmsnorm_gate.cu")


def _ext():
    return load_cuda_extension("hula_rmsnorm_gate", (_SRC,))


@torch.library.custom_op("hula::rmsnorm_gate_fwd", mutates_args=())
def _rmsnorm_gate_fwd_op(
    x: torch.Tensor,
    nw: torch.Tensor,
    gw: torch.Tensor,
    gb: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z, g, inv_rms = _ext().fwd(x, nw, gw, gb, eps)
    return z, g, inv_rms


@_rmsnorm_gate_fwd_op.register_fake
def _rmsnorm_gate_fwd_fake(
    x: torch.Tensor,
    nw: torch.Tensor,
    gw: torch.Tensor,
    gb: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z = torch.empty_like(x)
    g = torch.empty((*x.shape[:-1], 1), dtype=x.dtype, device=x.device)
    inv_rms = torch.empty((x.numel() // x.shape[-1],), dtype=torch.float32, device=x.device)
    return z, g, inv_rms


@torch.library.custom_op("hula::rmsnorm_gate_bwd", mutates_args=())
def _rmsnorm_gate_bwd_op(
    x: torch.Tensor,
    nw: torch.Tensor,
    gw: torch.Tensor,
    g: torch.Tensor,
    inv_rms: torch.Tensor,
    dz: torch.Tensor,
    dg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dx, dnw, dgw, dgb = _ext().bwd(x, nw, gw, g, inv_rms, dz, dg)
    return dx, dnw, dgw, dgb


@_rmsnorm_gate_bwd_op.register_fake
def _rmsnorm_gate_bwd_fake(
    x: torch.Tensor,
    nw: torch.Tensor,
    gw: torch.Tensor,
    g: torch.Tensor,
    inv_rms: torch.Tensor,
    dz: torch.Tensor,
    dg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x),
        torch.empty_like(nw),
        torch.empty_like(gw),
        torch.empty((1,), dtype=nw.dtype, device=nw.device),
    )


def _setup_context(ctx, inputs, output):
    x, nw, gw, gb, _eps = inputs
    _z, g, inv_rms = output
    ctx.save_for_backward(x, nw, gw, g, inv_rms)


def _backward(ctx, dz, dg, _d_inv_rms):
    x, nw, gw, g, inv_rms = ctx.saved_tensors
    if dz is None:
        dz = torch.zeros_like(x)
    if dg is None:
        dg = torch.zeros_like(g)
    dx, dnw, dgw, dgb = _rmsnorm_gate_bwd_op(x, nw, gw, g, inv_rms, dz, dg)
    return dx, dnw, dgw, dgb, None


_rmsnorm_gate_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def rmsnorm_gate_custom(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_w: torch.Tensor,
    gate_b: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA Pre-RMSNorm + ScalarGate (compatible with BF16 autocast & torch.compile)."""
    # Under torch.amp.autocast(bf16), x may be bf16 while master params nw/gw/gb are fp32:
    # cast params to target compute dtype (autographed cleanly back to fp32 master grads!).
    target_dtype = (
        torch.bfloat16
        if (x.is_cuda and torch.is_autocast_enabled("cuda"))
        else x.dtype
    )
    if x.dtype != target_dtype:
        x = x.to(target_dtype)
    if norm_weight.dtype != target_dtype:
        norm_weight = norm_weight.to(target_dtype)
    if gate_w.dtype != target_dtype:
        gate_w = gate_w.to(target_dtype)
    if gate_b.dtype != target_dtype:
        gate_b = gate_b.to(target_dtype)

    z, g, _inv_rms = _rmsnorm_gate_fwd_op(x, norm_weight, gate_w, gate_b, float(eps))
    return z, g


register_custom_kernel("rmsnorm_gate", rmsnorm_gate_custom)
