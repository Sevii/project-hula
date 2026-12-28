"""Register-only Blackwell (sm_120) CUDA kernel for 4x4 Sinkhorn-Knopp forward + exact backward."""

from __future__ import annotations

from pathlib import Path

import torch

from models.trapdoor24.kernels.torch_ops import sinkhorn_4x4_torch
from shared.kernels.cuda_loader import load_cuda_extension
from shared.kernels.registry import register_custom_kernel

_SRC = str(Path(__file__).resolve().parent / "sinkhorn_4x4.cu")


def _ext():
    return load_cuda_extension("hula_trapdoor24_sinkhorn_4x4", (_SRC,))


@torch.library.custom_op("hula::trapdoor24_sinkhorn_4x4_fwd", mutates_args=())
def _sinkhorn_fwd_op(logits: torch.Tensor, iters: int) -> torch.Tensor:
    return _ext().fwd(logits, iters)


@_sinkhorn_fwd_op.register_fake
def _sinkhorn_fwd_fake(logits: torch.Tensor, iters: int) -> torch.Tensor:
    return torch.empty_like(logits)


@torch.library.custom_op("hula::trapdoor24_sinkhorn_4x4_bwd", mutates_args=())
def _sinkhorn_bwd_op(logits: torch.Tensor, dp: torch.Tensor, iters: int) -> torch.Tensor:
    return _ext().bwd(logits, dp, iters)


@_sinkhorn_bwd_op.register_fake
def _sinkhorn_bwd_fake(logits: torch.Tensor, dp: torch.Tensor, iters: int) -> torch.Tensor:
    return torch.empty_like(logits)


def _setup_context(ctx, inputs, output):
    logits, iters = inputs
    ctx.save_for_backward(logits)
    ctx.iters = int(iters)


def _backward(ctx, dp):
    (logits,) = ctx.saved_tensors
    if dp is None:
        return None, None
    return _sinkhorn_bwd_op(logits, dp.float(), ctx.iters), None


_sinkhorn_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def sinkhorn_4x4_custom(logits: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """Register-only CUDA 4x4 Sinkhorn-Knopp (falls back to PyTorch on CPU or K != 4)."""
    if (
        (not logits.is_cuda)
        or logits.ndim < 2
        or logits.shape[-1] != 4
        or logits.shape[-2] != 4
        or iters < 1
        or iters > 32
    ):
        return sinkhorn_4x4_torch(logits, iters=iters)

    xf = logits.float()
    if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
        return _ext().fwd(xf, int(iters))
    return _sinkhorn_fwd_op(xf, int(iters))


register_custom_kernel("trapdoor_sinkhorn", sinkhorn_4x4_custom)
