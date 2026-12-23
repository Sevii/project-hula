"""Three-backend kernel registry (ref / torch / custom) for DeepSeek 4.1 Flash plugins."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from hula.config import KernelBackend
from hula.kernels import reference, torch_ops

_REF_OPS: dict[str, Callable[..., Any]] = {
    "rmsnorm": reference.rmsnorm_ref,
    "rmsnorm_gate": reference.rmsnorm_gate_ref,
    "swiglu": reference.swiglu_ref,
    "rope": reference.apply_rope_ref,
    "pass2_attn": reference.pass2_attention_ref,
    "cross_entropy": reference.cross_entropy_ref,
}

_TORCH_OPS: dict[str, Callable[..., Any]] = {
    "rmsnorm": torch_ops.rmsnorm_torch,
    "rmsnorm_gate": torch_ops.rmsnorm_gate_torch,
    "swiglu": torch_ops.swiglu_torch,
    "rope": torch_ops.apply_rope_torch,
    "pass2_attn": torch_ops.pass2_attention_torch,
    "cross_entropy": torch_ops.cross_entropy_torch,
}

_CUSTOM_OPS: dict[str, Callable[..., Any]] = {}


def register_custom_kernel(op_name: str, fn: Callable[..., Any]) -> None:
    """Register a DeepSeek 4.1 Flash custom CUDA/Triton kernel for an operator."""
    if op_name not in _REF_OPS:
        raise ValueError(f"Unknown op_name '{op_name}'. Valid ops: {sorted(_REF_OPS)}")
    _CUSTOM_OPS[op_name] = fn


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
                f"Drop a verified kernel into hula/kernels/custom/{op_name}/ and register it."
            )
        return _CUSTOM_OPS[op_name]
    raise ValueError(f"Unknown kernel backend: {backend}")
