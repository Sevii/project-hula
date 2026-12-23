"""PyTorch baseline operators for ProbeLoop-50M probe math (exact FP32)."""

from __future__ import annotations

from models.probeloop50.kernels.reference import probe_post_ref, probe_pre_ref

probe_pre_torch = probe_pre_ref
probe_post_torch = probe_post_ref
