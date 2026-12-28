"""Read-only hooks on native Hula inference paths."""

from collections import defaultdict
from dataclasses import dataclass

import torch

from shared.model_api import final_hidden


@dataclass(frozen=True)
class Site:
    module: torch.nn.Module
    width: int
    call: int = 0
    branch: int | None = None


def sites(model, depth=None):
    cfg = model.cfg
    registry = {}
    kwargs = {}

    def mlp(name, block, call=0, branch=None):
        registry[name + ".mlp_hidden"] = Site(
            block.w_down, block.w_down.in_features, call, branch
        )

    if model.ARCH == "mantis_hive":
        base = model.base
        depth = cfg.default_eval_cycles if depth is None else depth
        kwargs = {"cycles": depth, "intra_doc_mask": False}
        mlp("coda", base.coda)
        registry["coda.resid_post"] = Site(base.final_norm, cfg.d_model)
        mlp("prelude", base.prelude)
        counts = defaultdict(int)
        for i in range(cfg.r_sync):
            block = model._sync_block(i)
            mlp(f"sync{i}", block, counts[block])
            counts[block] += 1
    elif model.ARCH in ("loop30", "probeloop50"):
        paired = False
        if model.ARCH == "loop30":
            fixed = 1 if cfg.mode == "one_pass" else 2
            if depth not in (None, fixed):
                raise ValueError("Loop30 depth is fixed by mode")
            depth = fixed
        else:
            paired = cfg.mode not in ("warmstart", "ordinary_recurrence")
            if cfg.mode == "warmstart" and depth not in (None, 1):
                raise ValueError("Warmstart uses one round")
            depth = (
                1
                if cfg.mode == "warmstart"
                else (cfg.eval_rounds if depth is None else depth)
            )
            kwargs["n_rounds"] = depth
        for prefix, blocks in (
            ("in", model.input_blocks),
            ("out", model.output_blocks),
        ):
            for i, block in enumerate(blocks):
                mlp(f"{prefix}{i}", block)
        for i, block in enumerate(model.core_blocks):
            for r in range(depth):
                name = f"core{i}.r{r + 1}"
                if paired:
                    mlp(name + ".pos", block, r, 0)
                    mlp(name + ".neg", block, r, 1)
                else:
                    mlp(name, block, r)
        registry["final.resid_pre_norm"] = Site(model.final_norm, cfg.d_model)
    else:
        raise ValueError(f"No verified research sites for {model.ARCH}")
    if depth < 1:
        raise ValueError("Depth must be positive")
    return registry, kwargs, depth


@torch.inference_mode()
def collect(model, tokens, registry, selected, kwargs):
    if model.training:
        raise ValueError("Use model.eval() for research")
    calls = defaultdict(int)
    wanted = defaultdict(list)
    values = {}
    for name in selected:
        site = registry[name]
        wanted[site.module, site.call].append((name, site))

    def hook(module, inputs):
        for name, site in wanted[module, calls[module]]:
            x = inputs[0]
            batch, length = tokens.shape
            if x.shape != (
                batch * (2 if site.branch is not None else 1),
                length,
                site.width,
            ):
                raise ValueError(f"Unexpected dimensions for {name}")
            if site.branch is not None:
                x = x.chunk(2)[site.branch]
            values[name] = (
                x.detach().to(device="cpu", dtype=torch.float32, copy=True).numpy()
            )
        calls[module] += 1

    handles = []
    try:
        for module in {m for m, _ in wanted}:
            handles.append(module.register_forward_pre_hook(hook))
        final_hidden(model, tokens, **kwargs)
        for module in calls:
            if calls[module] != 1 + max(
                s.call for s in registry.values() if s.module is module
            ):
                raise ValueError("Unexpected number of layer invocations")
        if values.keys() != set(selected):
            raise ValueError("Missing research hook")
        return values
    finally:
        for handle in handles:
            handle.remove()
