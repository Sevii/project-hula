"""Pure-PyTorch FP32 reference oracles for Termite-35M Torus Cellular Automaton operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.trapdoor24.model import parameter_free_rms

MODE_NORMAL = 0
MODE_SEVER = 1
MODE_MEAN_FIELD = 2

TORUS_MODE_TO_ID: dict[str, int] = {
    "normal": MODE_NORMAL,
    "sever_channels": MODE_SEVER,
    "mean_field_collapse": MODE_MEAN_FIELD,
    "zero_dark_cells": MODE_NORMAL,
}


def termite_torus_wave_ref(
    c_state: torch.Tensor,
    sense_upd: torch.Tensor,
    c_seed: torch.Tensor,
    w_send: torch.Tensor,
    w_recv: torch.Tensor,
    g_self: torch.Tensor,
    g_seed: torch.Tensor,
    cell_norm2: torch.Tensor,
    nbr_idx: torch.Tensor,
    opp_dir: torch.Tensor,
    eps: float = 1e-6,
    mode_id: int = MODE_NORMAL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference for Termite-35M sensory merge + FP32 4-neighbor torus wave + anchor + cell_norm2 + transpose.

    Inputs:
      c_state:    [N, C, D] (FP32 or BF16)
      sense_upd:  [N, S, D] (same dtype as c_state, S <= C)
      c_seed:     [N, C, D] (same dtype as c_state)
      w_send:     [C, 4, R, D] (FP32, 4 * R == D)
      w_recv:     [C, D, D] (FP32)
      g_self:     [C, D] (FP32)
      g_seed:     [C, D] (FP32)
      cell_norm2: [C, D] (FP32)
      nbr_idx:    [C, 4] (int64)
      opp_dir:    [4] (int64)
    Returns:
      c_mid: [N, C, D] (same dtype as c_state)
      z_ffn: [C, N, D] (same dtype as c_state, already transposed for batched GEMM)
    """
    n, nc, dc = c_state.shape
    ns = sense_upd.shape[1]
    rc = w_send.shape[2]
    in_dtype = c_state.dtype

    # Sensory residual merge runs in activation dtype to match Termite-35M step() bit-for-bit
    c_sensed = torch.cat((c_state[:, :ns, :] + sense_upd, c_state[:, ns:, :]), dim=1)

    with torch.autocast(device_type=c_state.device.type, enabled=False):
        c_sensed_f = c_sensed.float()
        alpha_seed = torch.sigmoid(g_seed.float()).unsqueeze(0)  # [1, C, D]
        if mode_id == MODE_SEVER:
            c_after_wave = c_sensed_f
        else:
            unit_c = parameter_free_rms(c_sensed_f, eps)
            msgs_out = torch.einsum("ncd,ckrd->nckr", unit_c, w_send.float())  # [N, C, 4, R]
            if mode_id == MODE_MEAN_FIELD:
                mean_msg = (
                    msgs_out[:, :, opp_dir, :]
                    .mean(dim=1, keepdim=True)
                    .expand(n, nc, 4, rc)
                )
                msgs_in = mean_msg.reshape(n, nc, 4 * rc)
            else:
                msgs_in = msgs_out[:, nbr_idx, opp_dir, :].reshape(n, nc, 4 * rc)
            wave = torch.einsum("ncm,cdm->ncd", msgs_in, w_recv.float())
            alpha_self = torch.sigmoid(g_self.float()).unsqueeze(0)
            c_after_wave = c_sensed_f + (1.0 - alpha_self) * wave

        c_mid = ((1.0 - alpha_seed) * c_after_wave + alpha_seed * c_seed.float()).to(in_dtype)

        cm_f = c_mid.float()
        rstd2 = torch.rsqrt(cm_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        z_ffn = (cm_f * rstd2 * cell_norm2.float().unsqueeze(0)).to(in_dtype).transpose(0, 1).contiguous()

    return c_mid, z_ffn


def termite_cell_ffn_ref(
    z_ffn: torch.Tensor,
    c_mid: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Exact reference for Termite-35M 16-cell pinned SwiGLU specialists + transpose + residual add.

    Inputs:
      z_ffn:  [C, N, D] (FP32 or BF16)
      c_mid:  [N, C, D] (same dtype as z_ffn)
      w_gate: [C, F, D] (FP32 or same dtype)
      w_up:   [C, F, D] (FP32 or same dtype)
      w_down: [C, D, F] (FP32 or same dtype)
    Returns:
      c_out:  [N, C, D] (same dtype as z_ffn)
    """
    in_dtype = z_ffn.dtype
    gate = torch.bmm(z_ffn, w_gate.to(in_dtype).transpose(1, 2))
    up = torch.bmm(z_ffn, w_up.to(in_dtype).transpose(1, 2))
    act = (F.silu(gate.float()) * up.float()).to(in_dtype)
    upd = torch.bmm(act, w_down.to(in_dtype).transpose(1, 2)).transpose(0, 1)
    return c_mid + upd
