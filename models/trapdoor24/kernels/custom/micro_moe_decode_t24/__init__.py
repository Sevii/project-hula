"""1-Wave 64x256 ZERO-SMEM Blackwell (sm_120) Micro-MoE Decode kernel for Trapdoor24 (D=512, F_e=256, K=2, E=32)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from models.trapdoor24.kernels.torch_ops import trapdoor_moe_decode_torch
from shared.kernels.cuda_loader import load_cuda_extension
from shared.kernels.registry import register_custom_kernel

_SRC = str(Path(__file__).resolve().parent / "micro_moe_decode_t24.cu")


def _ext():
    return load_cuda_extension("hula_trapdoor24_micro_moe_decode", (_SRC,))


@torch.library.custom_op("hula::trapdoor24_moe_decode_fwd", mutates_args=())
def _t24_moe_fwd_op(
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


@_t24_moe_fwd_op.register_fake
def _t24_moe_fwd_fake(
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
    ctx.save_for_backward(*inputs)


def _backward(ctx, dy):
    z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down = ctx.saved_tensors
    if dy is None:
        return (None,) * 9

    n_tok, d = z.shape
    k = idx.shape[1]
    e_total, f_e, _ = r_gate.shape
    zf = z.float()
    dyf = dy.float()
    sh_gf, sh_uf, sh_df = sh_gate.float(), sh_up.float(), sh_down.float()
    r_gf, r_uf, r_df = r_gate.float(), r_up.float(), r_down.float()

    g_s = F.linear(zf, sh_gf)
    u_s = F.linear(zf, sh_uf)
    sig_s = torch.sigmoid(g_s)
    silu_s = g_s * sig_s
    act_s = silu_s * u_s
    dact_s = F.linear(dyf, sh_df.transpose(0, 1))
    dsh_down = (dyf.transpose(0, 1) @ act_s).to(sh_down.dtype)
    du_s = dact_s * silu_s
    dg_s = (dact_s * u_s) * (sig_s * (1.0 + g_s * (1.0 - sig_s)))
    dsh_gate = (dg_s.transpose(0, 1) @ zf).to(sh_gate.dtype)
    dsh_up = (du_s.transpose(0, 1) @ zf).to(sh_up.dtype)
    dz = F.linear(dg_s, sh_gf.transpose(0, 1)) + F.linear(du_s, sh_uf.transpose(0, 1))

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
    dz = (dz + dz_r).to(z.dtype)

    dr_down = torch.zeros((e_total, d, f_e), dtype=torch.float32, device=z.device).index_add(
        0, flat_idx, dout_r.unsqueeze(-1) * act_r.unsqueeze(1)
    ).to(r_down.dtype)
    dr_gate = torch.zeros((e_total, f_e, d), dtype=torch.float32, device=z.device).index_add(
        0, flat_idx, dg_r.unsqueeze(-1) * z_rep.unsqueeze(1)
    ).to(r_gate.dtype)
    dr_up = torch.zeros((e_total, f_e, d), dtype=torch.float32, device=z.device).index_add(
        0, flat_idx, du_r.unsqueeze(-1) * z_rep.unsqueeze(1)
    ).to(r_up.dtype)
    return dz, None, dweights, dsh_gate, dsh_up, dsh_down, dr_gate, dr_up, dr_down


_t24_moe_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def trapdoor_moe_decode_custom(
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
    """Blackwell 1-wave 64x256 zero-SMEM Micro-MoE decode (supports BF16xBF16 and mixed BF16xFP32!)."""
    if (not z.is_cuda) or (sh_gate.shape[0] != r_gate.shape[1]):
        return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    target_z = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else z.dtype
    if target_z not in (torch.bfloat16, torch.float32):
        return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    zc = z if z.dtype == target_z else z.to(target_z)
    wc = weights if weights.dtype == torch.float32 else weights.float()
    idxc = idx if idx.dtype == torch.int64 else idx.long()

    # Keep weights in their native dtype (BF16 or FP32) so mixed-precision path reads ONLY 3 active experts!
    w_dtype = sh_gate.dtype
    if w_dtype not in (torch.bfloat16, torch.float32) or r_gate.dtype != w_dtype:
        w_dtype = target_z
        sh_gate = sh_gate.to(w_dtype); sh_up = sh_up.to(w_dtype); sh_down = sh_down.to(w_dtype)
        r_gate = r_gate.to(w_dtype); r_up = r_up.to(w_dtype); r_down = r_down.to(w_dtype)

    if (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling()):
        return _ext().fwd(zc, idxc, wc, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    return _t24_moe_fwd_op(zc, idxc, wc, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


register_custom_kernel("trapdoor_moe_decode", trapdoor_moe_decode_custom)
