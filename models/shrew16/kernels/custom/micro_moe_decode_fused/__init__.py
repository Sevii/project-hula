"""Fused single-launch Blackwell (sm_120) CUDA kernel for Shrew-16M micro-MoE SwiGLU decode.

Drop-in replacement for the original two-launch `micro_moe_decode` kernel:
  - Combines gate/up+SiLU (stage 1) and down+top-k reduction (stage 2) into ONE kernel launch
    using a zero-atomic-allocation, CUDA-graph-safe sense-reversing device-wide barrier.
  - Reuses a single output+workspace allocation to cut caching-allocator CPU overhead.
  - Falls back to the conventional two-kernel / generic scalar path for shapes that cannot
    guarantee all CTAs are co-resident or for non-multiple-of-8 dimensions / FP32.
  - Still follows docs/kernel_authoring.md: lazy compilation, torch.library.custom_op +
    register_fake + register_autograd (zero torch.compile graph breaks), FP32 accumulation,
    bf16 autocast safety.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from models.shrew16.kernels.torch_ops import micro_moe_decode_torch
from shared.kernels.cuda_loader import load_cuda_extension
from shared.kernels.registry import register_custom_kernel

_SRC = str(Path(__file__).resolve().parent / "micro_moe_decode_fused.cu")


def _ext():
    return load_cuda_extension("hula_shrew16_micro_moe_decode_fused", (_SRC,))


@torch.library.custom_op("hula::shrew16_micro_moe_fused_fwd", mutates_args=())
def _micro_moe_fused_fwd_op(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    return _ext().fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


@_micro_moe_fused_fwd_op.register_fake
def _micro_moe_fused_fwd_fake(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(z)


def _setup_context(ctx, inputs, output):
    z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down = inputs
    ctx.save_for_backward(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


def _backward(ctx, dy):
    z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down = ctx.saved_tensors
    if dy is None:
        return (None,) * 9

    # Exact graph-break-free vectorized autograd with FP32 internal accumulation (Rule 4).
    n_tok, d = z.shape
    k = idx.shape[1]
    e_total, f_e, _ = r_gate.shape
    compute_dtype = z.dtype

    zf = z.float()
    dyf = dy.float()
    sh_gf, sh_uf, sh_df = sh_gate.float(), sh_up.float(), sh_down.float()
    r_gf, r_uf, r_df = r_gate.float(), r_up.float(), r_down.float()

    # Shared expert backward
    g_s = F.linear(zf, sh_gf)
    u_s = F.linear(zf, sh_uf)
    sig_s = torch.sigmoid(g_s)
    silu_s = g_s * sig_s
    act_s = silu_s * u_s
    dact_s = F.linear(dyf, sh_df.transpose(0, 1))
    dsh_down = (dyf.transpose(0, 1) @ act_s).to(compute_dtype)
    du_s = dact_s * silu_s
    dsilu_s = dact_s * u_s
    dg_s = dsilu_s * (sig_s * (1.0 + g_s * (1.0 - sig_s)))
    dsh_gate = (dg_s.transpose(0, 1) @ zf).to(compute_dtype)
    dsh_up = (du_s.transpose(0, 1) @ zf).to(compute_dtype)
    dz = F.linear(dg_s, sh_gf.transpose(0, 1)) + F.linear(du_s, sh_uf.transpose(0, 1))

    # Routed experts backward (vectorized bmm + index_add, zero Python loops)
    flat_idx = idx.reshape(-1)
    z_rep = zf.unsqueeze(1).expand(n_tok, k, d).reshape(n_tok * k, d)
    dy_rep = dyf.unsqueeze(1).expand(n_tok, k, d).reshape(n_tok * k, d)
    w_flat = weights.reshape(-1, 1).float()

    wg = r_gf.index_select(0, flat_idx)
    wu = r_uf.index_select(0, flat_idx)
    wd = r_df.index_select(0, flat_idx)

    g_r = torch.bmm(wg, z_rep.unsqueeze(-1)).squeeze(-1)
    u_r = torch.bmm(wu, z_rep.unsqueeze(-1)).squeeze(-1)
    sig_r = torch.sigmoid(g_r)
    silu_r = g_r * sig_r
    act_r = silu_r * u_r
    out_r = torch.bmm(wd, act_r.unsqueeze(-1)).squeeze(-1)

    dweights = (dy_rep * out_r).sum(dim=-1).view(n_tok, k).to(weights.dtype)
    dout_r = dy_rep * w_flat
    dact_r = torch.bmm(wd.transpose(1, 2), dout_r.unsqueeze(-1)).squeeze(-1)
    du_r = dact_r * silu_r
    dg_r = (dact_r * u_r) * (sig_r * (1.0 + g_r * (1.0 - sig_r)))

    dz_r = (
        torch.bmm(wg.transpose(1, 2), dg_r.unsqueeze(-1)).squeeze(-1)
        + torch.bmm(wu.transpose(1, 2), du_r.unsqueeze(-1)).squeeze(-1)
    ).view(n_tok, k, d).sum(dim=1)
    dz = (dz + dz_r).to(compute_dtype)

    dr_down_sel = dout_r.unsqueeze(-1) * act_r.unsqueeze(1)
    dr_gate_sel = dg_r.unsqueeze(-1) * z_rep.unsqueeze(1)
    dr_up_sel = du_r.unsqueeze(-1) * z_rep.unsqueeze(1)

    dr_down = torch.zeros((e_total, d, f_e), dtype=torch.float32, device=z.device).index_add(0, flat_idx, dr_down_sel).to(compute_dtype)
    dr_gate = torch.zeros((e_total, f_e, d), dtype=torch.float32, device=z.device).index_add(0, flat_idx, dr_gate_sel).to(compute_dtype)
    dr_up = torch.zeros((e_total, f_e, d), dtype=torch.float32, device=z.device).index_add(0, flat_idx, dr_up_sel).to(compute_dtype)

    return dz, None, dweights, dsh_gate, dsh_up, dsh_down, dr_gate, dr_up, dr_down


_micro_moe_fused_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def micro_moe_decode_fused_custom(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    """Fused single-launch Blackwell CUDA micro-MoE SwiGLU decode (torch fallback on CPU/odd shapes)."""
    # Common inference fast path: already-aligned CUDA BF16 tensors under no_grad and not
    # compiling/autocasting. Calling the registered extension op directly skips ~2 us/call of
    # torch.library dispatcher overhead in batch-1 decode; the custom_op path below remains the
    # single source of truth for autograd, autocast, and torch.compile(fullgraph=True).
    if (
        z.is_cuda
        and z.dtype == torch.bfloat16
        and idx.dtype == torch.int64
        and weights.dtype == torch.float32
        and sh_gate.dtype == torch.bfloat16
        and sh_up.dtype == torch.bfloat16
        and sh_down.dtype == torch.bfloat16
        and r_gate.dtype == torch.bfloat16
        and r_up.dtype == torch.bfloat16
        and r_down.dtype == torch.bfloat16
        and sh_gate.shape[0] == r_gate.shape[1]
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
        and not torch.compiler.is_compiling()
    ):
        return _ext().fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    if (not z.is_cuda) or (sh_gate.shape[0] != r_gate.shape[1]):
        return micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    target_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else z.dtype
    )
    if target_dtype not in (torch.bfloat16, torch.float32):
        return micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    if z.dtype != target_dtype:
        z = z.to(target_dtype)
    if sh_gate.dtype != target_dtype:
        sh_gate = sh_gate.to(target_dtype)
    if sh_up.dtype != target_dtype:
        sh_up = sh_up.to(target_dtype)
    if sh_down.dtype != target_dtype:
        sh_down = sh_down.to(target_dtype)
    if r_gate.dtype != target_dtype:
        r_gate = r_gate.to(target_dtype)
    if r_up.dtype != target_dtype:
        r_up = r_up.to(target_dtype)
    if r_down.dtype != target_dtype:
        r_down = r_down.to(target_dtype)
    if weights.dtype != torch.float32:
        weights = weights.float()
    if idx.dtype != torch.int64:
        idx = idx.long()

    return _micro_moe_fused_fwd_op(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


# Drop-in registration: replaces the original custom backend with the fused single-launch kernel.
register_custom_kernel("micro_moe_decode", micro_moe_decode_fused_custom)
