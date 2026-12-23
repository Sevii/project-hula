"""Ground-truth PyTorch reference implementations for all Loop30 operators.

Used for unit tests, FP32 gradient checks, and Astra's 2-key cross-branch
softmax gradient verification. Never uses detached LSE merges.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms * weight.float()).to(x.dtype)


def rmsnorm_gate_ref(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_w: torch.Tensor,
    gate_b: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    z = rmsnorm_ref(x, norm_weight, eps)
    # Scalar per token: [..., 1]
    logits = F.linear(z.float(), gate_w.float().unsqueeze(0), gate_b.float())
    g = torch.sigmoid(logits).to(x.dtype)
    return z, g


def swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def apply_rope_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q [B, Hq, T, D] and k [B, Hkv, T, D].

    cos, sin have shape [1, 1, T, D // 2] (or broadcastable).
    Uses standard half-split rotation matching Llama/GPT-NeoX.
    """
    half = q.shape[-1] // 2
    q1, q2 = q[..., :half].float(), q[..., half:].float()
    k1, k2 = k[..., :half].float(), k[..., half:].float()
    c = cos.float()
    s = sin.float()
    q_out = torch.cat([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1).to(q.dtype)
    k_out = torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1).to(k.dtype)
    return q_out, k_out


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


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
    """Exact single-softmax Pass-2 hybrid attention over global (k1,v1) + local (k2,v2).

    Shapes:
      q:  [B, Hq, Tq, D]
      k1: [B, Hkv, T1, D], v1: [B, Hkv, T1, D]
      k2: [B, Hkv, T2, D], v2: [B, Hkv, T2, D]
    When position tensors are omitted:
      - If Tq == T1 == T2: assumes aligned sequence positions 0..Tq-1 (training/prefill).
      - Otherwise: assumes all provided k1 and k2 keys are valid (e.g. 2-key test or decode).
    """
    b, h_q, t_q, d = q.shape
    h_kv = k1.shape[1]
    n_rep = h_q // h_kv
    t1 = k1.shape[2]
    t2 = k2.shape[2]

    k1_exp = _repeat_kv(k1, n_rep)
    v1_exp = _repeat_kv(v1, n_rep)
    k2_exp = _repeat_kv(k2, n_rep)
    v2_exp = _repeat_kv(v2, n_rep)

    k_cat = torch.cat([k1_exp, k2_exp], dim=2)  # [B, Hq, T1+T2, D]
    v_cat = torch.cat([v1_exp, v2_exp], dim=2)  # [B, Hq, T1+T2, D]

    scale = 1.0 / math.sqrt(d)
    scores = torch.matmul(q.float(), k_cat.float().transpose(-2, -1)) * scale

    if local_head_bias is not None:
        # local_head_bias: [Hq] added only to pass-2 local KV scores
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
    """Compute exact Pass-2 local attention probability mass per position & head without OOM.

    Returns tensor of shape [Hq, T] containing the mean (over batch) total softmax
    probability mass assigned to the Pass-2 local KV bank at each query position t.
    """
    b, h_q, t, d = q.shape
    h_kv = k1.shape[1]
    n_rep = h_q // h_kv
    k1_exp = _repeat_kv(k1, n_rep).float()
    k2_exp = _repeat_kv(k2, n_rep).float()
    q_f = q.float()
    scale = 1.0 / math.sqrt(d)

    local_mass = torch.zeros(h_q, t, device=q.device, dtype=torch.float32)
    pos_k = torch.arange(t, device=q.device).view(1, 1, 1, t)

    for q_start in range(0, t, chunk_size):
        q_end = min(t, q_start + chunk_size)
        qc = q_f[:, :, q_start:q_end, :]  # [B, Hq, C, D]
        pos_q = torch.arange(q_start, q_end, device=q.device).view(1, 1, q_end - q_start, 1)

        # Pass-1 causal scores up to q_end (keys >= q_end are strictly masked)
        s1 = torch.matmul(qc, k1_exp[:, :, :q_end, :].transpose(-2, -1)) * scale
        mask1 = pos_k[:, :, :, :q_end] <= pos_q
        s1 = s1.masked_fill(~mask1, float("-inf"))
        lse1 = torch.logsumexp(s1, dim=-1)  # [B, Hq, C]

        # Pass-2 local window scores: keys in [max(0, q_start - window + 1) .. q_end)
        k2_start = max(0, q_start - window + 1)
        s2 = torch.matmul(qc, k2_exp[:, :, k2_start:q_end, :].transpose(-2, -1)) * scale
        if local_head_bias is not None:
            s2 = s2 + local_head_bias.float().view(1, h_q, 1, 1)
        diff2 = pos_q - pos_k[:, :, :, k2_start:q_end]
        mask2 = (diff2 >= 0) & (diff2 < window)
        s2 = s2.masked_fill(~mask2, float("-inf"))
        lse2 = torch.logsumexp(s2, dim=-1)  # [B, Hq, C]

        # Exact total local probability mass = sigmoid(lse2 - lse1)
        mass = torch.sigmoid(lse2 - lse1)  # [B, Hq, C]
        local_mass[:, q_start:q_end] = mass.mean(dim=0)

    return local_mass


def cross_entropy_ref(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
