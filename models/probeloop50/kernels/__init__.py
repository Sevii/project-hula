"""ProbeLoop-50M specific kernels (fused probe pre/post math + custom kernel slot)."""

from models.probeloop50.kernels import reference, torch_ops
from shared.kernels.registry import register_op

register_op("probe_pre", reference.probe_pre_ref, torch_ops.probe_pre_torch)
register_op("probe_post", reference.probe_post_ref, torch_ops.probe_post_torch)
