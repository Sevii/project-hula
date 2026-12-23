"""Loop30-specific kernels (Pass-2 hybrid attention and fused RMSNorm + scalar gate)."""

from models.loop30.kernels import reference, torch_ops
from shared.kernels.registry import register_op

register_op("rmsnorm_gate", reference.rmsnorm_gate_ref, torch_ops.rmsnorm_gate_torch)
register_op("pass2_attn", reference.pass2_attention_ref, torch_ops.pass2_attention_torch)
