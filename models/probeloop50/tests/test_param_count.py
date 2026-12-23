"""Verify exact ProbeLoop-50M parameter counts, P(d) scaling law, KV budget, FLOP matching, and weight decay."""

from __future__ import annotations

import pytest
import torch

from models.probeloop50.config import (
    PROBELOOP50_EXACT_PARAMS,
    PROBELOOP50_WARMSTART_EXACT_PARAMS,
    ProbeLoop50ModelConfig,
    ProbeLoop50TrainConfig,
    probeloop_param_formula,
)
from models.probeloop50.model import ProbeLoop50Transformer, ProbeLoopKVCache


def test_exact_param_counts_all_modes():
    m_probe = ProbeLoop50Transformer(ProbeLoop50ModelConfig(mode="probe"))
    assert m_probe.count_parameters() == PROBELOOP50_EXACT_PARAMS == 50_054_400
    assert m_probe.cfg.expected_param_count() == PROBELOOP50_EXACT_PARAMS
    assert probeloop_param_formula(640) == PROBELOOP50_EXACT_PARAMS

    m_warm = ProbeLoop50Transformer(ProbeLoop50ModelConfig(mode="warmstart"))
    assert m_warm.count_parameters() == PROBELOOP50_WARMSTART_EXACT_PARAMS == 49_491_200
    assert m_warm.cfg.expected_param_count() == PROBELOOP50_WARMSTART_EXACT_PARAMS
    # P (153,600) + U (409,600) = 563,200 controller params
    assert m_probe.count_parameters() - m_warm.count_parameters() == 153_600 + 409_600

    m_rec = ProbeLoop50Transformer(ProbeLoop50ModelConfig(mode="ordinary_recurrence"))
    assert m_rec.count_parameters() == PROBELOOP50_WARMSTART_EXACT_PARAMS

    m_rand = ProbeLoop50Transformer(ProbeLoop50ModelConfig(mode="random_probe"))
    assert m_rand.count_parameters() == PROBELOOP50_WARMSTART_EXACT_PARAMS + 409_600

    m_mean = ProbeLoop50Transformer(ProbeLoop50ModelConfig(mode="mean_only"))
    assert m_mean.count_parameters() == PROBELOOP50_WARMSTART_EXACT_PARAMS + 153_600


@pytest.mark.parametrize("d_model", [256, 384, 512, 640, 768])
def test_size_sweep_formula(d_model: int):
    cfg = ProbeLoop50ModelConfig.for_width(d_model, mode="probe")
    expected = probeloop_param_formula(d_model)
    assert cfg.expected_param_count() == expected
    if d_model <= 512:
        m = ProbeLoop50Transformer(cfg)
        assert m.count_parameters() == expected


def test_weight_decay_excludes_only_norms():
    m = ProbeLoop50Transformer(ProbeLoop50ModelConfig(mode="probe"))
    groups = m.param_groups(weight_decay=0.1)
    decay_ids = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    no_decay_ids = {id(p) for g in groups if g["weight_decay"] == 0 for p in g["params"]}
    assert decay_ids.isdisjoint(no_decay_ids)

    for name, p in m.named_parameters():
        if "norm" in name:
            assert id(p) in no_decay_ids, f"Norm {name} must NOT have weight decay"
        else:
            assert id(p) in decay_ids, f"Matrix {name} must have weight decay 0.1"

    # 8 blocks * 2 norms + mem_norm + final_norm = 18 norms * 640 = 11,520 params
    no_decay_numel = sum(p.numel() for g in groups if g["weight_decay"] == 0 for p in g["params"])
    assert no_decay_numel == 18 * 640


def test_persistent_kv_budget_4k():
    # BF16 everywhere -> 40.0 MiB exact
    cfg_bf16 = ProbeLoop50ModelConfig(mode="probe", strict_fp32_core=False)
    cache_bf16 = ProbeLoopKVCache(cfg_bf16, batch_size=1, max_seq_len=4096, dtype=torch.bfloat16, device="cpu")
    assert cache_bf16.persistent_bytes() == 40 * 1024 * 1024
    assert cfg_bf16.persistent_kv_bytes(4096, batch_size=1, inout_dtype_bytes=2) == 40 * 1024 * 1024

    # BF16 in/out (20 MiB) + FP32 core (40 MiB) -> 60.0 MiB exact
    cfg_fp32 = ProbeLoop50ModelConfig(mode="probe", strict_fp32_core=True)
    cache_fp32 = ProbeLoopKVCache(cfg_fp32, batch_size=1, max_seq_len=4096, dtype=torch.bfloat16, device="cpu")
    assert cache_fp32.persistent_bytes() == 60 * 1024 * 1024
    assert cfg_fp32.persistent_kv_bytes(4096, batch_size=1, inout_dtype_bytes=2) == 60 * 1024 * 1024


def test_stage_presets_and_flop_matching():
    s1 = ProbeLoop50TrainConfig.for_stage("warmstart")
    s2a = ProbeLoop50TrainConfig.for_stage("probe")
    s2b = ProbeLoop50TrainConfig.for_stage("ctrl_recurrence")
    s2c = ProbeLoop50TrainConfig.for_stage("ctrl_random_probe")
    s2d = ProbeLoop50TrainConfig.for_stage("ctrl_mean_only")

    assert s1.total_steps == 7_630
    assert s2a.total_steps == 1_526
    assert s2a.model.strict_fp32_core is True
    assert s2b.model.strict_fp32_core is True
    assert s2b.model.valid_train_rounds == (4, 6, 8)
    assert s2c.total_steps == 1_526
    assert s2d.total_steps == 1_526

    # Verify FLOP-matched ordinary recurrence matches ProbeLoop total FLOPs within 0.2%
    flops_probe = s2a.total_tokens * s2a.model.training_flops_per_token()
    flops_ctrl = s2b.total_tokens * s2b.model.training_flops_per_token()
    assert abs(flops_probe - flops_ctrl) / flops_probe < 2e-3
    assert abs(s2a.lr_at_step(s2a.total_steps) - 1e-5) < 1e-9
    assert abs(s2b.lr_at_step(s2b.total_steps) - 1e-5) < 1e-9
