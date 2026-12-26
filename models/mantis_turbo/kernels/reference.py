"""Pure-PyTorch FP32 mathematical reference oracles for Mantis-Turbo Gear B operators."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.trapdoor24.model import parameter_free_rms

MODE_COMPARE = 0
MODE_UNIFORM = 1
MODE_FLIP_DIFF = 2
MODE_ZERO_DIFF = 3
MODE_CONTEXT_ONLY = 4

MODE_TO_ID: dict[str, int] = {
    "compare": MODE_COMPARE,
    "skip_last": MODE_COMPARE,
    "uniform": MODE_UNIFORM,
    "flip_diff": MODE_FLIP_DIFF,
    "zero_diff": MODE_ZERO_DIFF,
    "context_only": MODE_CONTEXT_ONLY,
}


def compare_prep_ref(
    lanes: torch.Tensor,
    qk_raw: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    diff_floor: float = 0.01,
    eps: float = 1e-6,
    mode_id: int = MODE_COMPARE,
    out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for Gear B RMSNorm + 4-lane peer controller + lane_inputs.

    Uses the algebraic linearity identity `qk(unit) = inv_rms * qk_raw` where `qk_raw = linear(lanes, w_qk)`.
    """
    lf = lanes.float()
    ms = lf.square().mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(ms + eps)
    unit = lf * inv_rms

    qk = qk_raw.float() * inv_rms
    r = w_read.shape[-1]
    q, k = qk.split(r, dim=-1)

    scores = (q @ k.transpose(-1, -2)) / math.sqrt(r)
    if mode_id == MODE_UNIFORM:
        scores = torch.zeros_like(scores)
    diag = torch.eye(4, dtype=torch.bool, device=lanes.device)
    peers = scores.masked_fill(diag, -torch.inf).softmax(dim=-1)

    read = (q @ w_read.float() + read_bias.float()).softmax(dim=-1)
    write = (k @ w_write.float() + write_bias.float()).tanh()

    coeff = read - (read.unsqueeze(-2) @ peers).squeeze(-2)
    context, diff = (torch.stack((read, coeff), dim=-2) @ unit).unbind(-2)

    power = unit.square().mean(dim=(-2, -1)).unsqueeze(-1)
    diff_sq_mean = diff.square().mean(dim=-1, keepdim=True)
    denom = (diff_sq_mean + diff_floor * power + eps).sqrt()

    u_out = parameter_free_rms(context, eps)
    diff_norm = diff / denom
    if mode_id == MODE_CONTEXT_ONLY:
        g_out = u_out
    elif mode_id == MODE_FLIP_DIFF:
        g_out = -diff_norm
    elif mode_id == MODE_ZERO_DIFF:
        g_out = torch.zeros_like(diff_norm)
    else:
        g_out = diff_norm

    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    return g_out.to(out_dtype), u_out.to(out_dtype), write


def compare_writeback_ref(
    lanes: torch.Tensor,
    update: torch.Tensor,
    write: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 reference for Gear B signed lane writeback."""
    delta = write.float().unsqueeze(-1) * update.float().unsqueeze(-2)
    return (lanes.float() + delta).to(lanes.dtype)


def compare_decode_ref(
    lanes: torch.Tensor,
    w_qk: torch.Tensor,
    w_read: torch.Tensor,
    w_write: torch.Tensor,
    read_bias: torch.Tensor,
    write_bias: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    diff_floor: float = 0.01,
    eps: float = 1e-6,
    mode_id: int = MODE_COMPARE,
) -> torch.Tensor:
    """Exact FP32 reference for the entire Gear B forward pass (for decode parity)."""
    unit = parameter_free_rms(lanes.float(), eps)
    qk = F.linear(unit, w_qk.float())
    r = w_read.shape[-1]
    q, k = qk.split(r, dim=-1)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(r)
    if mode_id == MODE_UNIFORM:
        scores = torch.zeros_like(scores)
    diag = torch.eye(4, dtype=torch.bool, device=lanes.device)
    peers = scores.masked_fill(diag, -torch.inf).softmax(dim=-1)
    read = (q @ w_read.float() + read_bias.float()).softmax(dim=-1)
    write = (k @ w_write.float() + write_bias.float()).tanh()

    coeff = read - (read.unsqueeze(-2) @ peers).squeeze(-2)
    context, diff = (torch.stack((read, coeff), dim=-2) @ unit).unbind(-2)
    power = unit.square().mean(dim=(-2, -1)).unsqueeze(-1)
    diff_sq_mean = diff.square().mean(dim=-1, keepdim=True)
    denom = (diff_sq_mean + diff_floor * power + eps).sqrt()

    u_out = parameter_free_rms(context, eps)
    diff_norm = diff / denom
    if mode_id == MODE_CONTEXT_ONLY:
        g_out = u_out
    elif mode_id == MODE_FLIP_DIFF:
        g_out = -diff_norm
    elif mode_id == MODE_ZERO_DIFF:
        g_out = torch.zeros_like(diff_norm)
    else:
        g_out = diff_norm

    g_proj = F.linear(g_out, w_gate.float())
    u_proj = F.linear(u_out, w_up.float())
    act = F.silu(g_proj) * u_proj
    update = F.linear(act, w_down.float())
    delta = write.unsqueeze(-1) * update.unsqueeze(-2)
    return (lanes.float() + delta).to(lanes.dtype)
