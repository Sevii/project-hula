"""Batched-expert Muon + AdamW hybrid optimizer for looped Micro-MoE transformers.

Key properties:
  1. 5-step bfloat16 Newton-Schulz orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`) on
     2D hidden weight matrices `[out, in]`.
  2. Independent per-expert 3D batched orthogonalization on stacked MoE tensors `[E, out, in]`
     (NEVER flattens across `E`).
  3. Moonlight aspect-ratio RMS scaling (`0.2 * sqrt(max(rows, cols))`) + decoupled weight decay.
  4. Per-group `lr_mult` support (e.g. `--core-lr-mult` for looped Sync/Burrow shared cores).
  5. Seamless unified `AdamW` parameter groups for embeddings, norms, routers, `p_lane`, and `mHC`,
     with full `state_dict()` / `load_state_dict()` checkpoint resume parity.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization supporting both 2D `[M, N]` and 3D `[E, M, N]` tensors."""
    if g.ndim not in (2, 3):
        raise ValueError(f"Newton-Schulz expects 2D or 3D tensor, got shape {tuple(g.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = g.dtype
    compute_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(compute_dtype)

    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)

    # Normalize each 2D matrix slice independently by its Frobenius norm
    norm = x.norm(dim=(-2, -1), keepdim=True) + 1e-7
    x = x / norm

    for _ in range(steps):
        aa = x @ x.transpose(-2, -1)
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x

    if transposed:
        x = x.transpose(-2, -1)
    return x.to(orig_dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Unified Muon (2D + 3D batched experts) + AdamW (embeddings/norms/1D/controllers) optimizer.

    Param group keys:
      - `use_muon`: bool (True -> Muon; False -> AdamW)
      - `lr`: float (base LR for that group; updated via `set_lrs(adam_lr, muon_lr)`)
      - `lr_mult`: float (default `1.0`, e.g. `--core-lr-mult` for looped cores)
      - `weight_decay`: float
      - `momentum`: float (Muon Nesterov momentum, default `0.95`)
      - `ns_steps`: int (Newton-Schulz iterations, default `5`)
      - `betas`: tuple[float, float] (AdamW betas, default `(0.9, 0.95)`)
      - `eps`: float (AdamW eps, default `1e-8`)
    """

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        *,
        muon_lr: float = 0.02,
        adam_lr: float = 4e-4,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        muon_weight_decay: float = 0.05,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        adam_weight_decay: float = 0.1,
    ) -> None:
        normalized_groups: list[dict[str, Any]] = []
        for grp in param_groups:
            g = dict(grp)
            use_muon = bool(g.get("use_muon", False))
            g["use_muon"] = use_muon
            g.setdefault("lr_mult", 1.0)
            if use_muon:
                g.setdefault("lr", muon_lr)
                g.setdefault("momentum", muon_momentum)
                g.setdefault("ns_steps", muon_ns_steps)
                g.setdefault("weight_decay", muon_weight_decay)
            else:
                g.setdefault("lr", adam_lr)
                g.setdefault("betas", adam_betas)
                g.setdefault("eps", adam_eps)
                g.setdefault("weight_decay", adam_weight_decay)
            normalized_groups.append(g)
        super().__init__(normalized_groups, defaults={})

    def set_lrs(self, *, adam_lr: float, muon_lr: float) -> None:
        """Update base LRs on all groups respecting each group's `lr_mult`."""
        for g in self.param_groups:
            base = muon_lr if g["use_muon"] else adam_lr
            g["lr"] = float(base) * float(g.get("lr_mult", 1.0))

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group["use_muon"]:
                beta = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1.0 - beta)
                    # Nesterov lookahead momentum
                    update_in = g.lerp(buf, beta)
                    orth = zeropower_via_newtonschulz5(update_in, steps=ns_steps)
                    # Moonlight aspect-ratio RMS scaling: 0.2 * sqrt(max(rows, cols))
                    rows, cols = p.shape[-2], p.shape[-1]
                    scale = 0.2 * math.sqrt(float(max(rows, cols)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**t
                    bc2 = 1.0 - beta2**t
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, denom, value=-step_size)

        return loss
