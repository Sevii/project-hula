"""Shrew-16M-specific kernels (fused batch-1..N micro-MoE SwiGLU decode)."""

from models.shrew16.kernels import reference, torch_ops
from shared.kernels.registry import register_op

register_op("micro_moe_decode", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)

# Auto-register verified custom CUDA kernels (lazy-compiled on first CUDA call)
import models.shrew16.kernels.custom.micro_moe_decode  # noqa: F401
