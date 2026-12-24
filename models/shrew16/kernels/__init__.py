"""Shrew-16M-specific kernels (fused batch-1..N micro-MoE SwiGLU decode)."""

from models.shrew16.kernels import reference, torch_ops
from shared.kernels.registry import register_op

register_op("micro_moe_decode", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)
register_op("micro_moe_decode_fused", reference.micro_moe_decode_ref, torch_ops.micro_moe_decode_torch)

# Auto-register verified custom CUDA kernels (lazy-compiled on first CUDA call)
import models.shrew16.kernels.custom.micro_moe_decode  # noqa: F401
# Single-launch fused kernel overrides `micro_moe_decode` custom backend and is also
# exposed under the explicit alias `micro_moe_decode_fused`.
import models.shrew16.kernels.custom.micro_moe_decode_fused  # noqa: F401
from shared.kernels.registry import register_custom_kernel
from models.shrew16.kernels.custom.micro_moe_decode_fused import micro_moe_decode_fused_custom
register_custom_kernel("micro_moe_decode_fused", micro_moe_decode_fused_custom)
