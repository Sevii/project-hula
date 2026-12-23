"""Ground-truth PyTorch reference implementations for Loop30-specific operators."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from shared.kernels.reference import repeat_kv, rmsnorm_ref


def rmsnorm_gate_ref(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_w: torch.Tensor,
    gate_b: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    z = rmsnorm_ref(x, norm_weight, eps)
    logits = F.linear(z.float(), gate_w.float().unsqueeze(0), gate_b.float())
    g = torch.sigmoid(logits).to(x.dtype)
    return z, g


def pass2_attention_ref(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    k2: torch.Tensor,
    v2: torch.Tensor,
    window: int = 256,
    local_head_bias: torch.Tensor | None = None,
    q_positions: torch.Tensor | None = None,
    k1_positions: torch.Tensor | None = None,
    k2_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact single-softmax Pass-2 hybrid attention over global (k1,v1) + local (k2,v2)."""
    b, h_q, t_q, d = q.shape
    h_kv = k1.shape[1]
    n_rep = h_q // h_kv
    t1 = k1.shape[2]
    t2 = k2.shape[2]

    k1_exp = repeat_kv(k1, n_rep)
    v1_exp = repeat_kv(v1, n_rep)
    k2_exp = repeat_kv(k2, n_rep)
    v2_exp = repeat_kv(v2, n_rep)

    k_cat = torch.cat([k1_exp, k2_exp], dim=2)
    v_cat = torch.cat([v1_exp, v2_exp], dim=2)

    scale = 1.0 / math.sqrt(d)
    scores = torch.matmul(q.float(), k_cat.float().transpose(-2, -1)) * scale

    if local_head_bias is not None:
        scores[:, :, :, t1:] = scores[:, :, :, t1:] + local_head_bias.float().view(1, h_q, 1, 1)

    if q_positions is not None and k1_positions is not None and k2_positions is not None:
        qp = q_positions.view(1, 1, t_q, 1)
        p1_ok = k1_positions.view(1, 1, 1, t1) <= qp
        diff2 = qp - k2_positions.view(1, 1, 1, t2)
        p2_ok = (diff2 >= 0) & (diff2 < window)
        allowed = torch.cat([p1_ok, p2_ok], dim=-1)
        scores = scores.masked_fill(~allowed, float("-inf"))
    elif t_q == t1 == t2 and t_q > 1:
        pos = torch.arange(t_q, device=q.device)
        qp = pos.view(1, 1, t_q, 1)
        kp = pos.view(1, 1, 1, t_q)
        p1_ok = kp <= qp
        diff2 = qp - kp
        p2_ok = (diff2 >= 0) & (diff2 < window)
        allowed = torch.cat([p1_ok, p2_ok], dim=-1)
        scores = scores.masked_fill(~allowed, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_cat.float())
    return out.to(q.dtype)


@torch.no_grad()
def measure_pass2_local_mass_chunked(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    window: int = 256,
    local_head_bias: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute exact Pass-2 local attention probability mass per position & head without OOM."""
    b, h_q, t, d = q.shape
    h_kv = k1.shape[1]
    n_rep = h_q // h_kv
    k1_exp = repeat_kv(k1, n_rep).float()
    k2_exp = repeat_kv(k2, n_rep).float()
    q_f = q.float()
    scale = 1.0 / math.sqrt(d)

    local_mass = torch.zeros(h_q, t, device=q.device, dtype=torch.float32)
    pos_k = torch.arange(t, device=q.device).view(1, 1, 1, t)

    for q_start in range(0, t, chunk_size):
        q_end = min(t, q_start + chunk_size)
        qc = q_f[:, :, q_start:q_end, :]
        pos_q = torch.arange(q_start, q_end, device=q.device).view(1, 1, q_end - q_start, 1)

        s1 = torch.matmul(qc, k1_exp[:, :, :q_end, :].transpose(-2, -1)) * scale
        mask1 = pos_k[:, :, :, :q_end] <= pos_q
        s1 = s1.masked_fill(~mask1, float("-inf"))
        lse1 = torch.logsumexp(s1, dim=-1)

        k2_start = max(0, q_start - window + 1)
        s2 = torch.matmul(qc, k2_exp[:, :, k2_start:q_end, :].transpose(-2, -1)) * scale
        if local_head_bias is not None:
            s2 = s2 + local_head_bias.float().view(1, h_q, 1, 1)
        diff2 = pos_q - pos_k[:, :, :, k2_start:q_end]
        mask2 = (diff2 >= 0) & (diff2 < window)
        s2 = s2.masked_fill(~mask2, float("-inf"))
        lse2 = torch.logsumexp(s2, dim=-1)

        mass = torch.sigmoid(lse2 - lse1)
        local_mass[:, q_start:q_end] = mass.mean(dim=0)

    return local_mass
