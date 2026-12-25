"""Trapdoor Spider (`trapdoor24`) operator registry and custom Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

from models.trapdoor24.kernels import reference, torch_ops
from shared.kernels.registry import register_op

register_op("trapdoor_sinkhorn", reference.sinkhorn_4x4_ref, torch_ops.sinkhorn_4x4_torch)
register_op(
    "trapdoor_mhc_scatter_combine",
    reference.mhc_scatter_combine_ref,
    torch_ops.mhc_scatter_combine_torch,
)
register_op(
    "trapdoor_mhc_mix_writeback",
    reference.mhc_mix_writeback_ref,
    torch_ops.mhc_mix_writeback_torch,
)
register_op(
    "trapdoor_moe_decode",
    reference.trapdoor_moe_decode_ref,
    torch_ops.trapdoor_moe_decode_torch,
)

# Auto-register verified custom CUDA kernels (compilation is strictly lazy on first CUDA call!)
import models.trapdoor24.kernels.custom.mhc_lane_ops  # noqa: F401
import models.trapdoor24.kernels.custom.micro_moe_decode_t24  # noqa: F401
import models.trapdoor24.kernels.custom.sinkhorn_4x4  # noqa: F401
