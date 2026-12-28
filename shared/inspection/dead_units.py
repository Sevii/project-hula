"""Dead-neuron, dead-head, Taylor |act*grad| importance, head knockout, and verified pruning analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn

from shared.inspection.adapter import ModelAdapter


def _safe_median(t: torch.Tensor) -> float:
    return float(t.median().item()) if t.numel() > 0 else 0.0


def _classify_units(
    contrib: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    max_abs: torch.Tensor,
    taylor: torch.Tensor,
) -> dict[str, Any]:
    """4-way dead-capacity taxonomy for SwiGLU / GELU hidden neurons."""
    n = int(contrib.numel())
    med_c = max(1e-12, _safe_median(contrib))
    med_t = max(1e-12, _safe_median(taylor))
    med_s = max(1e-12, _safe_median(std))

    is_low_taylor = taylor < (0.01 * med_t)
    is_low_contrib = contrib < (0.05 * med_c)
    is_dead = is_low_taylor & is_low_contrib
    is_nullspace = is_low_taylor & (~is_low_contrib)
    is_constant = (~is_dead) & (~is_nullspace) & (mean.abs() > 3.0 * std.clamp(min=1e-12)) & (std < 0.05 * med_s)
    is_sparse = (~is_dead) & (~is_nullspace) & (~is_constant) & (max_abs > 12.0 * std.clamp(min=1e-12))
    is_active = (~is_dead) & (~is_nullspace) & (~is_constant) & (~is_sparse)

    # Compact 16-bin log10 Taylor histogram for dashboard plotting
    log_t = torch.log10(taylor.clamp(min=1e-12))
    lo, hi = float(log_t.min().item()), float(log_t.max().item())
    if hi - lo < 1e-6:
        hi = lo + 1.0
    hist_counts = torch.histc(log_t, bins=16, min=lo, max=hi).int().tolist()

    return {
        "n_units": n,
        "counts": {
            "active": int(is_active.sum().item()),
            "sparse_specialist": int(is_sparse.sum().item()),
            "constant_bias": int(is_constant.sum().item()),
            "nullspace_active": int(is_nullspace.sum().item()),
            "dead": int(is_dead.sum().item()),
        },
        "dead_frac": float(is_dead.float().mean().item()),
        "low_importance_frac": float(is_low_taylor.float().mean().item()),
        "median_contrib": med_c,
        "median_taylor": med_t,
        "taylor_log10_hist": {"min": lo, "max": hi, "counts": hist_counts},
    }


def analyze_dead_units(
    adapter: ModelAdapter,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    run_pruning_curve: bool = False,
    run_head_knockout: bool = False,
    prune_fracs: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.50),
) -> dict[str, Any]:
    """Measure SwiGLU neuron, controller bottleneck, and attention-head liveness via activation + Taylor |act*grad|."""
    model = adapter.model
    was_training = model.training
    model.eval()
    dev = adapter.device
    use_bf16 = dev.type == "cuda"

    # Collect target Linear modules whose INPUT is the hidden neuron / head vector
    mlp_targets: list[tuple[str, nn.Linear]] = []
    head_targets: list[tuple[str, nn.Linear, int, int]] = []
    ctrl_targets: list[tuple[str, nn.Linear]] = []

    for bname, blk in adapter.iter_blocks():
        mlp_targets.append((bname, blk.w_down))
        head_targets.append((bname, blk.wo, blk.n_q_heads, blk.head_dim))

    if getattr(model, "probe_controller", None) is not None:
        ctrl_targets.append(("probe_P", model.probe_controller.fc2))  # type: ignore[union-attr]
    if getattr(model, "update_controller", None) is not None:
        ctrl_targets.append(("update_U", model.update_controller.fc2))  # type: ignore[union-attr]

    # Running accumulators (FP32 on device)
    unit_sum: dict[str, torch.Tensor] = {}
    unit_sq: dict[str, torch.Tensor] = {}
    unit_abs: dict[str, torch.Tensor] = {}
    unit_max: dict[str, torch.Tensor] = {}
    unit_taylor: dict[str, torch.Tensor] = {}
    unit_count: dict[str, int] = defaultdict(int)

    head_contrib: dict[str, torch.Tensor] = {}
    head_taylor: dict[str, torch.Tensor] = {}
    head_count: dict[str, int] = defaultdict(int)

    # Saved per-call input activations (stack for shared core blocks called multiple times per forward!)
    saved_inputs: dict[str, list[torch.Tensor]] = defaultdict(list)
    handles: list[Any] = []

    def register_unit_hooks(key: str, mod: nn.Linear) -> None:
        dim = mod.in_features
        unit_sum[key] = torch.zeros(dim, device=dev, dtype=torch.float64)
        unit_sq[key] = torch.zeros(dim, device=dev, dtype=torch.float64)
        unit_abs[key] = torch.zeros(dim, device=dev, dtype=torch.float64)
        unit_max[key] = torch.zeros(dim, device=dev, dtype=torch.float32)
        unit_taylor[key] = torch.zeros(dim, device=dev, dtype=torch.float64)

        def fwd_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            a = inp[0].detach().float()
            flat = a.reshape(-1, dim)
            unit_sum[key] += flat.sum(dim=0, dtype=torch.float64)
            unit_sq[key] += flat.pow(2).sum(dim=0, dtype=torch.float64)
            unit_abs[key] += flat.abs().sum(dim=0, dtype=torch.float64)
            unit_max[key] = torch.maximum(unit_max[key], flat.abs().max(dim=0).values)
            unit_count[key] += flat.shape[0]
            saved_inputs[key].append(a)

        def bwd_hook(_m: nn.Module, grad_inp: tuple[torch.Tensor | None, ...], _grad_out: tuple[torch.Tensor | None, ...]) -> None:
            if not saved_inputs[key] or grad_inp[0] is None:
                return
            a = saved_inputs[key].pop()
            g = grad_inp[0].detach().float()
            prod = (a * g).abs().reshape(-1, dim)
            unit_taylor[key] += prod.sum(dim=0, dtype=torch.float64)

        handles.append(mod.register_forward_hook(fwd_hook))
        handles.append(mod.register_full_backward_hook(bwd_hook))

    def register_head_hooks(key: str, mod: nn.Linear, n_heads: int, head_dim: int) -> None:
        head_contrib[key] = torch.zeros(n_heads, device=dev, dtype=torch.float64)
        head_taylor[key] = torch.zeros(n_heads, device=dev, dtype=torch.float64)
        w_o = mod.weight.detach().float()  # [D, H*Dh]
        w_slices = [w_o[:, h * head_dim : (h + 1) * head_dim] for h in range(n_heads)]

        def fwd_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            a = inp[0].detach().float()  # [B, T, H*Dh]
            flat = a.reshape(-1, n_heads, head_dim)
            for h in range(n_heads):
                proj = flat[:, h, :] @ w_slices[h].T
                head_contrib[key][h] += proj.norm(dim=-1).sum(dtype=torch.float64)
            head_count[key] += flat.shape[0]
            saved_inputs[f"head:{key}"].append(a)

        def bwd_hook(_m: nn.Module, grad_inp: tuple[torch.Tensor | None, ...], _grad_out: tuple[torch.Tensor | None, ...]) -> None:
            skey = f"head:{key}"
            if not saved_inputs[skey] or grad_inp[0] is None:
                return
            a = saved_inputs[skey].pop()
            g = grad_inp[0].detach().float()
            prod = (a * g).abs().reshape(-1, n_heads, head_dim).sum(dim=-1)  # [N, H]
            head_taylor[key] += prod.sum(dim=0, dtype=torch.float64)

        handles.append(mod.register_forward_hook(fwd_hook))
        handles.append(mod.register_full_backward_hook(bwd_hook))

    for bname, mod in mlp_targets:
        register_unit_hooks(f"mlp:{bname}", mod)
    for cname, mod in ctrl_targets:
        register_unit_hooks(f"ctrl:{cname}", mod)
    for bname, mod, nh, hd in head_targets:
        register_head_hooks(bname, mod, nh, hd)

    # Temporarily ensure grads are enabled for Taylor accumulation (without modifying weights)
    base_losses: list[float] = []
    try:
        for x, y in batches:
            model.zero_grad(set_to_none=True)
            saved_inputs.clear()
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss, _ = model(x, targets=y)
            assert loss is not None
            base_losses.append(float(loss.item()))
            loss.backward()
        model.zero_grad(set_to_none=True)
    finally:
        for h in handles:
            h.remove()

    base_loss = sum(base_losses) / max(1, len(base_losses))

    mlp_summary: dict[str, Any] = {}
    mlp_taylor_vectors: dict[str, torch.Tensor] = {}
    for bname, mod in mlp_targets:
        key = f"mlp:{bname}"
        cnt = max(1, unit_count[key])
        col_norms = mod.weight.detach().float().norm(dim=0)  # [d_ff]
        mean = (unit_sum[key] / cnt).float()
        var = (unit_sq[key] / cnt - mean.double().pow(2)).clamp(min=0.0).float()
        std = var.sqrt()
        contrib = (unit_abs[key] / cnt).float() * col_norms
        taylor = (unit_taylor[key] / cnt).float()
        mlp_taylor_vectors[bname] = taylor.cpu()
        mlp_summary[bname] = _classify_units(contrib, mean, std, unit_max[key], taylor)

    ctrl_summary: dict[str, Any] = {}
    for cname, mod in ctrl_targets:
        key = f"ctrl:{cname}"
        cnt = max(1, unit_count[key])
        col_norms = mod.weight.detach().float().norm(dim=0)
        mean = (unit_sum[key] / cnt).float()
        var = (unit_sq[key] / cnt - mean.double().pow(2)).clamp(min=0.0).float()
        std = var.sqrt()
        contrib = (unit_abs[key] / cnt).float() * col_norms
        taylor = (unit_taylor[key] / cnt).float()
        ctrl_summary[cname] = _classify_units(contrib, mean, std, unit_max[key], taylor)

    heads_summary: dict[str, Any] = {}
    for bname, _mod, nh, _hd in head_targets:
        cnt = max(1, head_count[bname])
        c_vec = (head_contrib[bname] / cnt).float()
        t_vec = (head_taylor[bname] / cnt).float()
        med_t = max(1e-12, _safe_median(t_vec))
        heads_summary[bname] = {
            "n_heads": nh,
            "contrib": [float(v) for v in c_vec.tolist()],
            "taylor": [float(v) for v in t_vec.tolist()],
            "dead_heads": [int(i) for i in range(nh) if float(t_vec[i].item()) < 0.05 * med_t],
        }

    # Global dead-neuron totals
    tot_units = sum(v["n_units"] for v in mlp_summary.values())
    tot_dead = sum(v["counts"]["dead"] for v in mlp_summary.values())
    tot_null = sum(v["counts"]["nullspace_active"] for v in mlp_summary.values())

    result: dict[str, Any] = {
        "base_val_loss": base_loss,
        "mlp_blocks": mlp_summary,
        "controllers": ctrl_summary,
        "heads": heads_summary,
        "totals": {
            "mlp_neurons": tot_units,
            "mlp_dead": tot_dead,
            "mlp_nullspace": tot_null,
            "mlp_dead_frac": tot_dead / max(1, tot_units),
            "mlp_low_importance_frac": (tot_dead + tot_null) / max(1, tot_units),
        },
    }

    # Verified pruning curve: actually zero-mask the lowest-Taylor SwiGLU neurons and measure real delta val_loss
    if run_pruning_curve and batches:
        eval_subset = batches[: max(1, min(8, len(batches)))]
        with torch.no_grad():
            ref_losses = []
            for x, y in eval_subset:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, l0, _ = model(x, targets=y)
                assert l0 is not None
                ref_losses.append(float(l0.item()))
            ref_loss = sum(ref_losses) / len(ref_losses)

        all_scores = torch.cat([mlp_taylor_vectors[b] for b, _ in mlp_targets])
        pruning_curve: list[dict[str, float]] = [{"prune_frac": 0.0, "val_loss": ref_loss, "delta_loss": 0.0}]
        for frac in prune_fracs:
            thresh = float(torch.quantile(all_scores, frac).item())
            p_handles = []
            actual_pruned = 0
            for bname, mod in mlp_targets:
                mask = (mlp_taylor_vectors[bname] > thresh).to(dev)
                actual_pruned += int((~mask).sum().item())

                def _make_pre_hook(m_vec: torch.Tensor):
                    def _pre(_m: nn.Module, inp: tuple[torch.Tensor, ...]):
                        return (inp[0] * m_vec.to(inp[0].dtype),)

                    return _pre

                p_handles.append(mod.register_forward_pre_hook(_make_pre_hook(mask)))

            try:
                with torch.no_grad():
                    p_losses = []
                    for x, y in eval_subset:
                        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                            _, lp, _ = model(x, targets=y)
                        assert lp is not None
                        p_losses.append(float(lp.item()))
                    p_loss = sum(p_losses) / len(p_losses)
            finally:
                for h in p_handles:
                    h.remove()

            pruning_curve.append(
                {
                    "prune_frac": actual_pruned / max(1, tot_units),
                    "val_loss": p_loss,
                    "delta_loss": p_loss - ref_loss,
                }
            )
        result["pruning_curve"] = pruning_curve

    # Full block x head causal knockout grid
    if run_head_knockout and batches:
        eval_subset = batches[: max(1, min(4, len(batches)))]
        with torch.no_grad():
            ref_losses = []
            for x, y in eval_subset:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, l0, _ = model(x, targets=y)
                assert l0 is not None
                ref_losses.append(float(l0.item()))
            ref_loss = sum(ref_losses) / len(ref_losses)

        knockout_grid: dict[str, list[float]] = {}
        for bname, mod, nh, hd in head_targets:
            deltas: list[float] = []
            for h_idx in range(nh):
                mask = torch.ones(nh * hd, device=dev, dtype=torch.float32)
                mask[h_idx * hd : (h_idx + 1) * hd] = 0.0

                def _pre_head(_m: nn.Module, inp: tuple[torch.Tensor, ...], mv: torch.Tensor = mask):
                    return (inp[0] * mv.to(inp[0].dtype),)

                handle = mod.register_forward_pre_hook(_pre_head)
                try:
                    with torch.no_grad():
                        k_losses = []
                        for x, y in eval_subset:
                            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                                _, lk, _ = model(x, targets=y)
                            assert lk is not None
                            k_losses.append(float(lk.item()))
                        deltas.append(sum(k_losses) / len(k_losses) - ref_loss)
                finally:
                    handle.remove()
            knockout_grid[bname] = deltas
        result["head_knockout_delta_loss"] = knockout_grid

    if was_training:
        model.train()
    return result
