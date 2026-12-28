"""Ground-truth FP32 PyTorch reference operators for ProbeLoop-50M probe math."""

from __future__ import annotations

import torch


def feat_rms(x: torch.Tensor) -> torch.Tensor:
    """Feature-wise RMS computed independently at each position."""
    return x.pow(2).mean(dim=-1, keepdim=True).sqrt()


def probe_pre_ref(
    h: torch.Tensor,
    v: torch.Tensor,
    probe_scale: float = 0.1,
    rms_eps: float = 1e-6,
    h_min_rms: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute unit-RMS probe direction u, scale a, and paired perturbed states (h + a*u, h - a*u) in FP32."""
    h_f = h.float()
    v_f = v.float()
    u = v_f / feat_rms(v_f).clamp(min=rms_eps)
    a = probe_scale * feat_rms(h_f).clamp(min=h_min_rms)
    au = a * u
    return u, a, h_f + au, h_f - au


def probe_post_ref(
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    u: torch.Tensor,
    a: torch.Tensor,
    response_clip: float = 5.0,
    rms_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute skip-subtracted signed response d, RMS-clipped state s_new, and midpoint (y_pos + y_neg)/2."""
    yp = y_pos.float()
    yn = y_neg.float()
    u_f = u.float()
    a_f = a.float()
    two_a = 2.0 * a_f
    d = (yp - yn - two_a * u_f) / two_a
    d_rms = feat_rms(d).clamp(min=rms_eps)
    scale = (response_clip / d_rms).clamp(max=1.0)
    s_new = d * scale
    midpoint = 0.5 * (yp + yn)
    return d, s_new, midpoint
