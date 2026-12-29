"""Shared access to the final exit of native Hula models."""

from typing import Any

import torch

RAPTOR_ARCHES = (
    "mantis_raptor",
    "mantis_raptor_split",
    "mantis_raptor_asymmetric",
    "mantis_raptor_adaptive",
    "mantis_raptor_memory",
)

# Only these variants can skip the entire loop on prompt prefixes. Hive
# needs three cycles to populate its snapshot before decoding the suffix.
ZERO_PREFIX_MANTIS_ARCHES = ("mantis_turbo", *RAPTOR_ARCHES, "mantis_prime", "kestrel50", "chameleon38", "termite35", "weaver29")
MANTIS_ARCHES = (*ZERO_PREFIX_MANTIS_ARCHES, "mantis_hive")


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
