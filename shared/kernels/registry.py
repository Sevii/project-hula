"""Extensible three-backend kernel registry (ref / torch / custom) for Project Hula.

Shared ops (rmsnorm, swiglu, rope, rope_single, cross_entropy) are registered at import
time. Model packages (e.g. models/loop30/kernels, models/probeloop50/kernels) register
their architecture-specific operators into the same registry via `register_op`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from shared.kernels import reference, torch_ops

KernelBackend = Literal["ref", "torch", "custom"]

_REF_OPS: dict[str, Callable[..., Any]] = {
    "rmsnorm": reference.rmsnorm_ref,
    "swiglu": reference.swiglu_ref,
    "rope": reference.apply_rope_ref,
    "rope_single": reference.apply_rope_single_ref,
    "cross_entropy": reference.cross_entropy_ref,
}

_TORCH_OPS: dict[str, Callable[..., Any]] = {
    "rmsnorm": torch_ops.rmsnorm_torch,
    "swiglu": torch_ops.swiglu_torch,
    "rope": torch_ops.apply_rope_torch,
    "rope_single": torch_ops.apply_rope_single_torch,
    "cross_entropy": torch_ops.cross_entropy_torch,
}

_CUSTOM_OPS: dict[str, Callable[..., Any]] = {}


@dataclass
class KernelConfig:
    """Per-operator kernel backend selection (ref / torch / custom)."""

    default: KernelBackend = "torch"
    pass2_attn: KernelBackend | None = None
    rmsnorm: KernelBackend | None = None
    rmsnorm_gate: KernelBackend | None = None
    swiglu: KernelBackend | None = None
    rope: KernelBackend | None = None
    cross_entropy: KernelBackend | None = None
    overrides: dict[str, KernelBackend] = field(default_factory=dict)

    def backend_for(self, op_name: str) -> KernelBackend:
        if op_name in self.overrides:
            return self.overrides[op_name]
        override = getattr(self, op_name, None)
        return override if override is not None else self.default

    def resolved_map(self, ops: tuple[str, ...] | None = None) -> dict[str, str]:
        target_ops = ops if ops is not None else tuple(sorted(_REF_OPS.keys()))
        return {op: self.backend_for(op) for op in target_ops}


def register_op(
    op_name: str,
    ref_fn: Callable[..., Any],
    torch_fn: Callable[..., Any],
) -> None:
    """Register a model-specific operator's reference and torch baseline implementations."""
    _REF_OPS[op_name] = ref_fn
    _TORCH_OPS[op_name] = torch_fn


def register_custom_kernel(op_name: str, fn: Callable[..., Any]) -> None:
    """Register a custom CUDA/Triton kernel for an operator."""
    if op_name not in _REF_OPS:
        raise ValueError(f"Unknown op_name '{op_name}'. Valid ops: {sorted(_REF_OPS)}")
    _CUSTOM_OPS[op_name] = fn


def list_ops() -> list[str]:
    return sorted(_REF_OPS.keys())


def list_custom_kernels() -> list[str]:
    return sorted(_CUSTOM_OPS.keys())


def get_op(op_name: str, backend: KernelBackend) -> Callable[..., Any]:
    """Dispatch operator implementation by backend ('ref', 'torch', 'custom')."""
    if backend == "ref":
        return _REF_OPS[op_name]
    if backend == "torch":
        return _TORCH_OPS[op_name]
    if backend == "custom":
        if op_name not in _CUSTOM_OPS:
            raise KeyError(
                f"Custom kernel for '{op_name}' is not registered. "
                f"Drop a verified kernel into custom/{op_name}/ and register it."
            )
        return _CUSTOM_OPS[op_name]
    raise ValueError(f"Unknown kernel backend: {backend}")
