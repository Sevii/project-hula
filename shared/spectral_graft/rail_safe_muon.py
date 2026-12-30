"""Rail-Safe NorMuon + AdamW optimizer for Stage-0 spectrally grafted models.

Addresses three failure modes of vanilla Muon on a Stage-0 grafted model:
  1. Ballast/bias rail corruption: slices off rail columns (`[rail_start:]` on input-dim
     matrices) and rail rows (`[rail_start:]` on output-dim matrices) BEFORE Newton-Schulz
     orthogonalization so `B0`-scale rail gradients never bleed across orthogonalized updates.
     Constant ballast row `d_star` in output projections (`wo`, `w_down`) and column `d_star`
     in `tok_emb` can be held fixed (`freeze_ballast_rail=True`) or updated without decay.
  2. Row variance distortion (NorMuon): tracks per-output-row EMA of squared Newton-Schulz
     update norms so low-norm grafted and freshly initialized neurons receive balanced updates.
  3. Early Step-0 basin shock (optional spine warmup): ramps LR on the grafted spine slice
     `[0:rank)` from `spine_warmup_mult` -> `1.0` over `spine_warmup_steps` while the free
     complement trains at full LR.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn

from shared.muon import zeropower_via_newtonschulz5


def build_loop30_rail_safe_param_groups(
    model: nn.Module,
    *,
    rail_start: int | None,
    d_star: int | None,
    spine_end: int = 0,
    muon_weight_decay: float = 0.05,
    adam_weight_decay: float = 0.1,
) -> list[dict[str, Any]]:
    """Classify Loop30 parameters for `RailSafeNorMuonAdamW` with explicit rail metadata."""
    muon_in_rail: list[nn.Parameter] = []
    muon_out_rail: list[nn.Parameter] = []
    emb_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = []

    d_model = int(getattr(model.cfg, "d_model", 512))
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "tok_emb.weight":
            emb_params.append(p)
        elif p.ndim != 2 or "norm" in name or name.endswith(".bias") or "core_gates" in name:
            norm_params.append(p)
        elif name.endswith(".wo.weight") or name.endswith(".w_down.weight"):
            # Output projection [d_model, in_dim]: rows [rail_start:] are residual rails.
            assert p.shape[0] == d_model
            muon_out_rail.append(p)
        else:
            # Input projection [out_dim, d_model] (wq, wk, wv, w_gate, w_up): cols [rail_start:] are rails.
            assert p.shape[1] == d_model
            muon_in_rail.append(p)

    groups: list[dict[str, Any]] = []
    if muon_in_rail:
        groups.append(
            {
                "params": muon_in_rail,
                "use_muon": True,
                "rail_axis": 1 if rail_start is not None else None,
                "rail_start": rail_start,
                "d_star": d_star,
                "spine_axis": 1 if spine_end > 0 else None,
                "spine_end": spine_end,
                "weight_decay": muon_weight_decay,
                "lr_mult": 1.0,
                "group": "muon_in_proj",
            }
        )
    if muon_out_rail:
        groups.append(
            {
                "params": muon_out_rail,
                "use_muon": True,
                "rail_axis": 0 if rail_start is not None else None,
                "rail_start": rail_start,
                "d_star": d_star,
                "spine_axis": 0 if spine_end > 0 else None,
                "spine_end": spine_end,
                "weight_decay": muon_weight_decay,
                "lr_mult": 1.0,
                "group": "muon_out_proj",
            }
        )
    if emb_params:
        groups.append(
            {
                "params": emb_params,
                "use_muon": False,
                "is_embedding": True,
                "rail_start": rail_start,
                "d_star": d_star,
                "spine_end": spine_end,
                "weight_decay": adam_weight_decay,
                "lr_mult": 1.0,
                "group": "adam_emb",
            }
        )
    if norm_params:
        groups.append(
            {
                "params": norm_params,
                "use_muon": False,
                "weight_decay": 0.0,
                "lr_mult": 1.0,
                "group": "adam_norms",
            }
        )
    return groups


class RailSafeNorMuonAdamW(torch.optim.Optimizer):
    """Neuron-normalized Muon with strict ballast-rail isolation and optional spine warmup."""

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        *,
        muon_lr: float = 0.003,
        adam_lr: float = 3e-4,
        muon_momentum: float = 0.95,
        normuon_beta2: float = 0.95,
        muon_ns_steps: int = 5,
        muon_weight_decay: float = 0.05,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        adam_weight_decay: float = 0.1,
        freeze_ballast_rail: bool = True,
        rail_freeze_steps: int | None = None,
        rail_lr_scale: float | None = None,
        spine_warmup_steps: int = 0,
        spine_warmup_mult: float = 0.1,
    ) -> None:
        normalized: list[dict[str, Any]] = []
        for grp in param_groups:
            g = dict(grp)
            use_muon = bool(g.get("use_muon", False))
            g["use_muon"] = use_muon
            g.setdefault("lr_mult", 1.0)
            g.setdefault("rail_axis", None)
            g.setdefault("rail_start", None)
            g.setdefault("d_star", None)
            g.setdefault("spine_axis", None)
            g.setdefault("spine_end", 0)
            g.setdefault("is_embedding", False)
            if use_muon:
                g.setdefault("lr", muon_lr)
                g.setdefault("adam_lr", adam_lr)
                g.setdefault("momentum", muon_momentum)
                g.setdefault("normuon_beta2", normuon_beta2)
                g.setdefault("ns_steps", muon_ns_steps)
                g.setdefault("weight_decay", muon_weight_decay)
                g.setdefault("betas", adam_betas)
                g.setdefault("eps", adam_eps)
            else:
                g.setdefault("lr", adam_lr)
                g.setdefault("betas", adam_betas)
                g.setdefault("eps", adam_eps)
                g.setdefault("weight_decay", adam_weight_decay)
            normalized.append(g)
        super().__init__(normalized, defaults={})
        self.freeze_ballast_rail = bool(freeze_ballast_rail)
        self.rail_freeze_steps = int(rail_freeze_steps) if rail_freeze_steps is not None else None
        self.rail_lr_scale = rail_lr_scale
        self.spine_warmup_steps = int(spine_warmup_steps)
        self.spine_warmup_mult = float(spine_warmup_mult)
        self._global_step = 0

    def _ballast_frozen(self) -> bool:
        if not self.freeze_ballast_rail:
            return False
        if self.rail_freeze_steps is not None and self._global_step > self.rail_freeze_steps:
            return False
        return True

    def set_lrs(self, *, adam_lr: float, muon_lr: float) -> None:
        for g in self.param_groups:
            mult = float(g.get("lr_mult", 1.0))
            if g["use_muon"]:
                g["lr"] = float(muon_lr) * mult
                g["adam_lr"] = float(adam_lr) * mult
            else:
                g["lr"] = float(adam_lr) * mult

    def _spine_scale(self) -> float:
        if self.spine_warmup_steps <= 0 or self._global_step >= self.spine_warmup_steps:
            return 1.0
        frac = float(self._global_step) / float(self.spine_warmup_steps)
        return self.spine_warmup_mult + (1.0 - self.spine_warmup_mult) * frac

    @staticmethod
    def _adam_update_tensor(
        p: torch.Tensor,
        g: torch.Tensor,
        state: dict[str, Any],
        key_prefix: str,
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
        step: int,
    ) -> None:
        mk, vk = f"{key_prefix}_m", f"{key_prefix}_v"
        if mk not in state:
            state[mk] = torch.zeros_like(p)
            state[vk] = torch.zeros_like(p)
        m, v = state[mk], state[vk]
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
        if wd != 0.0:
            p.mul_(1.0 - lr * wd)
        p.addcdiv_(m, denom, value=-(lr / bc1))

    @staticmethod
    def _normuon_update_slice(
        p_main: torch.Tensor,
        g_main: torch.Tensor,
        state: dict[str, Any],
        *,
        lr: float,
        wd: float,
        beta: float,
        beta2: float,
        ns_steps: int,
        step: int,
        spine_axis: int | None,
        spine_end: int,
        spine_scale: float,
    ) -> None:
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(p_main)
            state["row_v"] = torch.zeros((p_main.shape[0], 1), dtype=torch.float32, device=p_main.device)
        buf = state["momentum_buffer"]
        buf.lerp_(g_main, 1.0 - beta)
        update_in = g_main.lerp(buf, beta)
        orth = zeropower_via_newtonschulz5(update_in, steps=ns_steps)

        # NorMuon per-output-row variance normalization preserving global Moonlight RMS scale.
        row_v = state["row_v"]
        row_sq = orth.float().pow(2).mean(dim=-1, keepdim=True)
        row_v.mul_(beta2).add_(row_sq, alpha=1.0 - beta2)
        v_hat = row_v / (1.0 - beta2 ** step)
        normed = orth.float() / (v_hat.sqrt() + 1e-8)
        # Re-match RMS to Moonlight target (0.2 per-entry RMS before multiplying by lr):
        # since RMS(zeropower(G)) = 1/sqrt(max(rows, cols)), Moonlight's `0.2*sqrt(max)` gives RMS = 0.2.
        target_rms = 0.2
        cur_rms = normed.pow(2).mean().sqrt().clamp_min(1e-8)
        upd = (normed * (target_rms / cur_rms)).to(p_main.dtype)

        if spine_axis is not None and spine_end > 0 and spine_scale < 1.0:
            if spine_axis == 0:
                upd[:spine_end].mul_(spine_scale)
            else:
                upd[:, :spine_end].mul_(spine_scale)

        if wd != 0.0:
            if spine_axis is not None and spine_end > 0 and spine_scale < 1.0:
                # Match decoupled decay to local LR scale on the spine slice during warmup.
                p_main.mul_(1.0 - lr * wd)
                undo = (1.0 - lr * wd * spine_scale) / max(1e-8, 1.0 - lr * wd)
                if spine_axis == 0:
                    p_main[:spine_end].mul_(undo)
                else:
                    p_main[:, :spine_end].mul_(undo)
            else:
                p_main.mul_(1.0 - lr * wd)
        p_main.add_(upd, alpha=-lr)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._global_step += 1
        spine_scale = self._spine_scale()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            rail_start = group["rail_start"]
            d_star = group["d_star"]

            if group["use_muon"]:
                beta = float(group["momentum"])
                beta2 = float(group["normuon_beta2"])
                ns_steps = int(group["ns_steps"])
                adam_lr = float(group["adam_lr"])
                ab1, ab2 = group["betas"]
                aeps = float(group["eps"])
                rail_axis = group["rail_axis"]
                spine_axis = group["spine_axis"]
                spine_end = int(group["spine_end"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    state["step"] = state.get("step", 0) + 1
                    st = state["step"]

                    if rail_axis is None or rail_start is None:
                        self._normuon_update_slice(
                            p,
                            g,
                            state,
                            lr=lr,
                            wd=wd,
                            beta=beta,
                            beta2=beta2,
                            ns_steps=ns_steps,
                            step=st,
                            spine_axis=spine_axis,
                            spine_end=spine_end,
                            spine_scale=spine_scale,
                        )
                    elif rail_axis == 1:
                        self._normuon_update_slice(
                            p[:, :rail_start],
                            g[:, :rail_start],
                            state,
                            lr=lr,
                            wd=wd,
                            beta=beta,
                            beta2=beta2,
                            ns_steps=ns_steps,
                            step=st,
                            spine_axis=spine_axis,
                            spine_end=spine_end,
                            spine_scale=spine_scale,
                        )
                        # Rail input columns read x[:, D_STAR] ≈ B0 = sqrt(d_model), so a unit
                        # weight step shifts activations by B0. Scale rail AdamW LR by 1/(2*B0)
                        # (or explicit rail_lr_scale) to eliminate Step-1 rail shock!
                        b0_scale = (
                            float(self.rail_lr_scale)
                            if self.rail_lr_scale is not None
                            else 1.0 / (2.0 * math.sqrt(float(p.shape[1])))
                        )
                        rail_p = p[:, rail_start:]
                        rail_g = g[:, rail_start:]
                        self._adam_update_tensor(
                            rail_p,
                            rail_g,
                            state,
                            "rail",
                            lr=adam_lr * b0_scale,
                            beta1=ab1,
                            beta2=ab2,
                            eps=aeps,
                            wd=0.0,
                            step=st,
                        )
                    else:
                        # rail_axis == 0 (wo, w_down): protect ballast row d_star from residual drift.
                        self._normuon_update_slice(
                            p[:rail_start, :],
                            g[:rail_start, :],
                            state,
                            lr=lr,
                            wd=wd,
                            beta=beta,
                            beta2=beta2,
                            ns_steps=ns_steps,
                            step=st,
                            spine_axis=spine_axis,
                            spine_end=spine_end,
                            spine_scale=spine_scale,
                        )
                        rail_p = p[rail_start:, :]
                        rail_g = g[rail_start:, :].clone()
                        if self._ballast_frozen() and d_star is not None and d_star >= rail_start:
                            rail_g[d_star - rail_start, :].zero_()
                        self._adam_update_tensor(
                            rail_p,
                            rail_g,
                            state,
                            "rail",
                            lr=adam_lr,
                            beta1=ab1,
                            beta2=ab2,
                            eps=aeps,
                            wd=0.0,
                            step=st,
                        )
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                is_emb = bool(group["is_embedding"])
                spine_end = int(group["spine_end"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    state["step"] = state.get("step", 0) + 1
                    st = state["step"]
                    if is_emb and rail_start is not None:
                        # Protect ballast column d_star and apply zero decay to rail columns in tok_emb.
                        g_main = g[:, :rail_start]
                        if spine_end > 0 and spine_scale < 1.0:
                            g_main = g_main.clone()
                            g_main[:, :spine_end].mul_(spine_scale)
                        self._adam_update_tensor(
                            p[:, :rail_start],
                            g_main,
                            state,
                            "main",
                            lr=lr,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                            wd=wd,
                            step=st,
                        )
                        rail_g = g[:, rail_start:].clone()
                        if self._ballast_frozen() and d_star is not None and d_star >= rail_start:
                            rail_g[:, d_star - rail_start].zero_()
                        self._adam_update_tensor(
                            p[:, rail_start:],
                            rail_g,
                            state,
                            "rail",
                            lr=lr,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                            wd=0.0,
                            step=st,
                        )
                    else:
                        self._adam_update_tensor(
                            p,
                            g,
                            state,
                            "adam",
                            lr=lr,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                            wd=wd,
                            step=st,
                        )
        return loss
