"""Shrew-16M-specific kernels (fused batch-1..N micro-MoE SwiGLU decode)."""

from models.shrew16.kernels import reference, torch_ops
from shared.kernels.registry import register_custom_kernel, register_op

register_op("micro_moe_decode", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)
register_op("micro_moe_decode_fused", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)
register_op("micro_moe_decode_v2", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)

# Auto-register verified custom CUDA kernels (lazy-compiled on first CUDA call)
import models.shrew16.kernels.custom.micro_moe_decode
from models.shrew16.kernels.custom.micro_moe_decode_fused import (
    micro_moe_decode_fused_custom,
)

register_custom_kernel("micro_moe_decode_fused", micro_moe_decode_fused_custom)

# 1-wave 48-block ZERO-SMEM v2 kernel (also overrides default `micro_moe_decode` custom backend)
import models.shrew16.kernels.custom.micro_moe_decode_v2  # noqa: F401
