"""Shared access to the final exit of native Hula models."""

import inspect
from typing import Any

import torch

RAPTOR_ARCHES = (
    "mantis_raptor",
    "mantis_raptor_split",
    "mantis_raptor_asymmetric",
    "mantis_raptor_adaptive",
    "mantis_raptor_memory",
    "osprey50",
)

# Only these variants can skip the entire loop on prompt prefixes. Hive
# needs three cycles to populate its snapshot before decoding the suffix.
ZERO_PREFIX_MANTIS_ARCHES = (
    "mantis_turbo",
    *RAPTOR_ARCHES,
    "mantis_prime",
    "kestrel50",
    "chameleon38",
    "termite35",
    "weaver29",
    "nautilus24",
    "firefly27",
    "cuttlefish31",
    "scorpion32",
    "portia28",
    "archerfish33",
    "bombardier30",
)
MANTIS_ARCHES = (*ZERO_PREFIX_MANTIS_ARCHES, "mantis_hive", "sidewinder36", "pistolshrimp26")
TERMITE_TORUS_MODES = ("normal", "sever_channels", "mean_field_collapse", "zero_dark_cells")
TERMITE_TORUS_INTERVENTIONS = ("sever_channels", "mean_field_collapse", "zero_dark_cells")
NAUTILUS_STACK_MODES = ("normal", "flat_register", "fifo_corrupt", "max_depth_2")
NAUTILUS_STACK_INTERVENTIONS = ("flat_register", "fifo_corrupt", "max_depth_2")
FIREFLY_PHASE_MODES = ("normal", "zero_nope_phase", "uncoupled", "scramble_theta")
FIREFLY_PHASE_INTERVENTIONS = ("zero_nope_phase", "uncoupled", "scramble_theta")
CUTTLEFISH_OP_MODES = ("normal", "diagonal", "freeze_c1", "no_square")
CUTTLEFISH_OP_INTERVENTIONS = ("diagonal", "freeze_c1", "no_square")
SCORPION_SKEPTIC_MODES = ("normal", "off", "echo_chamber", "always_veto")
SCORPION_SKEPTIC_INTERVENTIONS = ("off", "echo_chamber", "always_veto")
PORTIA_CANVAS_MODES = ("normal", "causal", "diagonal_isolated")
PORTIA_CANVAS_INTERVENTIONS = ("causal", "diagonal_isolated")
SIDEWINDER_DECODE_MODES = ("wavefront_lossless", "serial_stage4", "stage1_only")
SIDEWINDER_DECODE_INTERVENTIONS = ("stage1_only",)
PISTOLSHRIMP_PISTON_MODES = ("normal", "zero_loops", "mask_pistons")
PISTOLSHRIMP_PISTON_INTERVENTIONS = ("zero_loops", "mask_pistons")
ARCHERFISH_SMC_MODES = ("normal", "no_prune_uniform", "single_particle")
ARCHERFISH_SMC_INTERVENTIONS = ("no_prune_uniform", "single_particle")
BOMBARDIER_GRAD_MODES = ("normal", "flip_sign", "random_direction")
BOMBARDIER_GRAD_INTERVENTIONS = ("flip_sign", "random_direction")


def supports_kwarg(fn: Any, name: str) -> bool:
    """Return True if `fn` explicitly accepts keyword argument `name` (or `**kwargs`)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def asymmetric_gen_kwargs(
    model: Any,
    *,
    cycles: int,
    gear: str = "compare",
    compare_options: Any = None,
    torus_mode: str | None = None,
    fsq_mode: str | None = None,
    stack_mode: str | None = None,
    ste_ops: bool | None = None,
    phase_mode: str | None = None,
    op_mode: str | None = None,
    skeptic_mode: str | None = None,
    canvas_mode: str | None = None,
    decode_mode: str | None = None,
    piston_mode: str | None = None,
    smc_mode: str | None = None,
    grad_mode: str | None = None,
) -> dict[str, Any]:
    """Build architecture-aware kwargs for `model.generate_asymmetric`."""
    arch = getattr(model, "ARCH", type(model).__name__)
    gen_fn = model.generate_asymmetric
    kw: dict[str, Any] = {"cycles_answer": cycles}
    if arch == "weaver29" and gear != "compare":
        raise ValueError(f"{arch} does not support gear={gear!r}")
    if supports_kwarg(gen_fn, "gear"):
        kw["gear"] = gear
    elif gear != "compare":
        raise ValueError(f"{arch} does not support gear={gear!r}")
    if torus_mode is not None:
        if not supports_kwarg(gen_fn, "torus_mode"):
            raise ValueError(f"{arch} does not support torus_mode={torus_mode!r}")
        kw["torus_mode"] = torus_mode
    if fsq_mode is not None:
        if not supports_kwarg(gen_fn, "fsq_mode"):
            raise ValueError(f"{arch} does not support fsq_mode={fsq_mode!r}")
        kw["fsq_mode"] = fsq_mode
    if stack_mode is not None:
        if not supports_kwarg(gen_fn, "stack_mode"):
            raise ValueError(f"{arch} does not support stack_mode={stack_mode!r}")
        kw["stack_mode"] = stack_mode
    if ste_ops is not None:
        if not supports_kwarg(gen_fn, "ste_ops"):
            raise ValueError(f"{arch} does not support ste_ops={ste_ops!r}")
        kw["ste_ops"] = ste_ops
    if phase_mode is not None:
        if not supports_kwarg(gen_fn, "phase_mode"):
            raise ValueError(f"{arch} does not support phase_mode={phase_mode!r}")
        kw["phase_mode"] = phase_mode
    if op_mode is not None:
        if not supports_kwarg(gen_fn, "op_mode"):
            raise ValueError(f"{arch} does not support op_mode={op_mode!r}")
        kw["op_mode"] = op_mode
    if skeptic_mode is not None:
        if not supports_kwarg(gen_fn, "skeptic_mode"):
            raise ValueError(f"{arch} does not support skeptic_mode={skeptic_mode!r}")
        kw["skeptic_mode"] = skeptic_mode
    if canvas_mode is not None:
        if not supports_kwarg(gen_fn, "canvas_mode"):
            raise ValueError(f"{arch} does not support canvas_mode={canvas_mode!r}")
        kw["canvas_mode"] = canvas_mode
    if decode_mode is not None:
        if not supports_kwarg(gen_fn, "decode_mode"):
            raise ValueError(f"{arch} does not support decode_mode={decode_mode!r}")
        kw["decode_mode"] = decode_mode
    if piston_mode is not None:
        if not supports_kwarg(gen_fn, "piston_mode"):
            raise ValueError(f"{arch} does not support piston_mode={piston_mode!r}")
        kw["piston_mode"] = piston_mode
    if smc_mode is not None:
        if not supports_kwarg(gen_fn, "smc_mode"):
            raise ValueError(f"{arch} does not support smc_mode={smc_mode!r}")
        kw["smc_mode"] = smc_mode
    if grad_mode is not None:
        if not supports_kwarg(gen_fn, "grad_mode"):
            raise ValueError(f"{arch} does not support grad_mode={grad_mode!r}")
        kw["grad_mode"] = grad_mode
    if compare_options is not None or supports_kwarg(gen_fn, "compare_options"):
        kw["compare_options"] = compare_options
    return kw


def hidden_eval_kwargs(
    model: Any,
    *,
    cycles: int,
    gear: str = "compare",
    collapse_lanes: bool = False,
    torus_mode: str | None = None,
    fsq_mode: str | None = None,
    stack_mode: str | None = None,
    ste_ops: bool | None = None,
    phase_mode: str | None = None,
    op_mode: str | None = None,
    skeptic_mode: str | None = None,
    canvas_mode: str | None = None,
    decode_mode: str | None = None,
    piston_mode: str | None = None,
    smc_mode: str | None = None,
    grad_mode: str | None = None,
    compare_options: Any = None,
    intra_doc_mask: bool = False,
) -> dict[str, Any]:
    """Build architecture-aware kwargs for `final_hidden(model, x, ...)`."""
    arch = getattr(model, "ARCH", "")
    fwd_fn = model.forward_hidden
    if arch not in MANTIS_ARCHES:
        if (
            gear != "compare"
            or collapse_lanes
            or torus_mode is not None
            or fsq_mode is not None
            or stack_mode is not None
            or ste_ops is not None
            or phase_mode is not None
            or op_mode is not None
            or skeptic_mode is not None
            or canvas_mode is not None
            or decode_mode is not None
            or piston_mode is not None
            or smc_mode is not None
            or grad_mode is not None
            or compare_options is not None
        ):
            raise ValueError(f"{arch or type(model).__name__} does not support Mantis/next-gen causal overrides")
        return {"r_burrow": cycles, "intra_doc_mask": intra_doc_mask}
    kw: dict[str, Any] = {"cycles": cycles, "intra_doc_mask": intra_doc_mask}
    if arch == "weaver29" and gear != "compare":
        raise ValueError(f"{arch} does not support gear={gear!r}")
    if supports_kwarg(fwd_fn, "gear"):
        kw["gear"] = gear
    elif gear != "compare":
        raise ValueError(f"{arch} does not support gear={gear!r}")
    if supports_kwarg(fwd_fn, "collapse_lanes"):
        kw["collapse_lanes"] = collapse_lanes
    elif collapse_lanes:
        raise ValueError(f"{arch} does not support collapse_lanes=True")
    if torus_mode is not None:
        if not supports_kwarg(fwd_fn, "torus_mode"):
            raise ValueError(f"{arch} does not support torus_mode={torus_mode!r}")
        kw["torus_mode"] = torus_mode
    if fsq_mode is not None:
        if not supports_kwarg(fwd_fn, "fsq_mode"):
            raise ValueError(f"{arch} does not support fsq_mode={fsq_mode!r}")
        kw["fsq_mode"] = fsq_mode
    if stack_mode is not None:
        if not supports_kwarg(fwd_fn, "stack_mode"):
            raise ValueError(f"{arch} does not support stack_mode={stack_mode!r}")
        kw["stack_mode"] = stack_mode
    if ste_ops is not None:
        if not supports_kwarg(fwd_fn, "ste_ops"):
            raise ValueError(f"{arch} does not support ste_ops={ste_ops!r}")
        kw["ste_ops"] = ste_ops
    if phase_mode is not None:
        if not supports_kwarg(fwd_fn, "phase_mode"):
            raise ValueError(f"{arch} does not support phase_mode={phase_mode!r}")
        kw["phase_mode"] = phase_mode
    if op_mode is not None:
        if not supports_kwarg(fwd_fn, "op_mode"):
            raise ValueError(f"{arch} does not support op_mode={op_mode!r}")
        kw["op_mode"] = op_mode
    if skeptic_mode is not None:
        if not supports_kwarg(fwd_fn, "skeptic_mode"):
            raise ValueError(f"{arch} does not support skeptic_mode={skeptic_mode!r}")
        kw["skeptic_mode"] = skeptic_mode
    if canvas_mode is not None:
        if not supports_kwarg(fwd_fn, "canvas_mode"):
            raise ValueError(f"{arch} does not support canvas_mode={canvas_mode!r}")
        kw["canvas_mode"] = canvas_mode
    if decode_mode is not None:
        if not supports_kwarg(fwd_fn, "decode_mode"):
            raise ValueError(f"{arch} does not support decode_mode={decode_mode!r}")
        kw["decode_mode"] = decode_mode
    if piston_mode is not None:
        if not supports_kwarg(fwd_fn, "piston_mode"):
            raise ValueError(f"{arch} does not support piston_mode={piston_mode!r}")
        kw["piston_mode"] = piston_mode
    if smc_mode is not None:
        if not supports_kwarg(fwd_fn, "smc_mode"):
            raise ValueError(f"{arch} does not support smc_mode={smc_mode!r}")
        kw["smc_mode"] = smc_mode
    if grad_mode is not None:
        if not supports_kwarg(fwd_fn, "grad_mode"):
            raise ValueError(f"{arch} does not support grad_mode={grad_mode!r}")
        kw["grad_mode"] = grad_mode
    if compare_options is not None:
        if not supports_kwarg(fwd_fn, "compare_options"):
            raise ValueError(f"{arch} does not support compare_options={compare_options!r}")
        kw["compare_options"] = compare_options
    return kw


def causal_interventions(
    model: Any,
    *,
    cycles: int | None = None,
    include_val_only: bool = False,
) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    """Return `(eval_cycles, [(label, kwargs), ...])` for architecture-native causal probes."""
    arch = getattr(model, "ARCH", "")
    if arch == "termite35":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"torus_mode": mode}) for mode in TERMITE_TORUS_INTERVENTIONS]
    if arch == "nautilus24":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"stack_mode": mode}) for mode in NAUTILUS_STACK_INTERVENTIONS]
    if arch == "firefly27":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"phase_mode": mode}) for mode in FIREFLY_PHASE_INTERVENTIONS]
    if arch == "cuttlefish31":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"op_mode": mode}) for mode in CUTTLEFISH_OP_INTERVENTIONS]
    if arch == "scorpion32":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"skeptic_mode": mode}) for mode in SCORPION_SKEPTIC_INTERVENTIONS]
    if arch == "portia28":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"canvas_mode": mode}) for mode in PORTIA_CANVAS_INTERVENTIONS]
    if arch == "sidewinder36":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"decode_mode": mode}) for mode in SIDEWINDER_DECODE_INTERVENTIONS]
    if arch == "pistolshrimp26":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"piston_mode": mode}) for mode in PISTOLSHRIMP_PISTON_INTERVENTIONS]
    if arch == "archerfish33":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"smc_mode": mode}) for mode in ARCHERFISH_SMC_INTERVENTIONS]
    if arch == "bombardier30":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [(mode, {"grad_mode": mode}) for mode in BOMBARDIER_GRAD_INTERVENTIONS]
    if arch == "weaver29":
        c = int(model.cfg.default_eval_cycles if cycles is None else cycles)
        return c, [
            ("continuous_bypass", {"fsq_mode": "continuous_bypass"}),
            ("corrupt_tape_step", {"fsq_mode": "corrupt_tape_step"}),
        ]
    if arch in MANTIS_ARCHES and supports_kwarg(model.forward_hidden, "gear"):
        default_c = model.cfg.default_eval_cycles if include_val_only else 9
        c = int(default_c if cycles is None else cycles)
        if include_val_only:
            modes: list[tuple[str, dict[str, Any]]] = [
                ("skip", {"gear": "skip"}),
                ("skip_last", {"gear": "skip_last"}),
                ("collapse_lanes", {"collapse_lanes": True}),
            ]
            if supports_kwarg(model.forward_hidden, "freeze_burrow1_routing"):
                modes.append(("freeze_burrow1_routing", {"freeze_burrow1_routing": True}))
            compare = getattr(model, "compare", None)
            if compare is not None and not getattr(compare, "context_only", False):
                modes.extend(
                    [
                        ("uniform", {"gear": "uniform"}),
                        ("flip_diff", {"gear": "flip_diff"}),
                        ("zero_diff", {"gear": "zero_diff"}),
                    ]
                )
            return c, modes
        return c, [
            ("skip_gear_b", {"gear": "skip", "collapse_lanes": False}),
            ("flip_diff", {"gear": "flip_diff", "collapse_lanes": False}),
            ("uniform_peers", {"gear": "uniform", "collapse_lanes": False}),
            ("collapse_lanes", {"gear": "compare", "collapse_lanes": True}),
        ]
    c = int(getattr(model.cfg, "default_eval_cycles", 9) if cycles is None else cycles)
    return c, []


def evaluation_kwargs(model: Any) -> dict[str, Any]:
    """Use the canonical depth and KV layout for each native Hula model in the frozen suite."""
    arch = getattr(model, "ARCH", None)
    if arch == "shrew16":
        passes = 1 if model.cfg.mode == "ctrl_dense_1pass" else 6
        return {"n_passes": passes, "kv_policy": "per_loop"}
    if arch == "trapdoor24":
        if model.cfg.mode == "ctrl_dense_1pass":
            return {"r_burrow": 0, "intra_doc_mask": False}
        return {"r_burrow": model.cfg.default_eval_burrow, "intra_doc_mask": False}
    if arch in MANTIS_ARCHES:
        return {"cycles": model.cfg.default_eval_cycles, "intra_doc_mask": False}
    if arch == "kestrel25":
        return {"r_burrow": model.cfg.default_eval_burrow, "intra_doc_mask": False}
    if arch == "gemma48":
        return {"passes": model.cfg.n_passes, "intra_doc_mask": False}
    return {}


def final_hidden(
    model: Any, input_ids: torch.Tensor, **kwargs: Any
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Return differentiable final states and diagnostics, skipping any auxiliary exit."""
    result = model.forward_hidden(input_ids, **kwargs)
    if not isinstance(result, tuple) or len(result) not in (2, 3):
        raise ValueError("forward_hidden must return (hidden, [mid_hidden,] diagnostics)")
    hidden, diag = result[0], result[-1]
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[:2] != input_ids.shape:
        raise ValueError("forward_hidden must return [batch, sequence, width] final states")
    mid = result[1] if len(result) == 3 else None
    if mid is not None and (not isinstance(mid, torch.Tensor) or mid.shape != hidden.shape):
        raise ValueError("forward_hidden intermediate exit must match the final state shape")
    if diag is not None and not isinstance(diag, dict):
        raise ValueError("forward_hidden diagnostics must be a dictionary or None")
    return hidden, diag
