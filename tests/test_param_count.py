"""Verify exact Loop30 parameter counts, persistent KV budget, FLOP ratio, and weight-decay groups."""

from __future__ import annotations

import torch

from hula.config import (
    LOOP30_STAGE1_EXACT_PARAMS,
    LOOP30_STAGE2_EXACT_PARAMS,
    Loop30ModelConfig,
    TrainConfig,
)
from hula.model import Loop30KVCache, Loop30Transformer


def test_exact_param_counts():
    m1 = Loop30Transformer(Loop30ModelConfig(mode="one_pass"))
    assert m1.count_parameters() == LOOP30_STAGE1_EXACT_PARAMS == 29_368_832
    assert m1.cfg.expected_param_count() == LOOP30_STAGE1_EXACT_PARAMS

    m2 = Loop30Transformer(Loop30ModelConfig(mode="two_pass_gated"))
    assert m2.count_parameters() == LOOP30_STAGE2_EXACT_PARAMS == 29_377_040
    assert m2.cfg.expected_param_count() == LOOP30_STAGE2_EXACT_PARAMS
    assert m2.count_parameters() - m1.count_parameters() == 8_208  # 16 * (512 + 1)

    # Optional v0.2 +32-param local KV head bias ablation
    m2_bias = Loop30Transformer(Loop30ModelConfig(mode="two_pass_gated", use_local_kv_head_bias=True))
    assert m2_bias.count_parameters() == LOOP30_STAGE2_EXACT_PARAMS + 32


def test_persistent_kv_budget_4k_bf16():
    cfg1 = Loop30ModelConfig(mode="one_pass")
    cache1 = Loop30KVCache(cfg1, batch_size=1, max_seq_len=4096, dtype=torch.bfloat16, device="cpu")
    assert cache1.persistent_bytes() == 32 * 1024 * 1024  # 32.0 MiB exact

    cfg2 = Loop30ModelConfig(mode="two_pass_gated")
    cache2 = Loop30KVCache(cfg2, batch_size=1, max_seq_len=4096, dtype=torch.bfloat16, device="cpu")
    assert cache2.persistent_bytes() == 33 * 1024 * 1024  # 33.0 MiB exact
    assert cfg2.persistent_kv_bytes(4096, batch_size=1, dtype_bytes=2) == 33 * 1024 * 1024


def test_weight_decay_excludes_all_norms_and_gates():
    m2 = Loop30Transformer(Loop30ModelConfig(mode="two_pass_gated"))
    groups = m2.param_groups(weight_decay=0.1, gate_lr_mult=50.0, gate_bias_lr_mult=200.0)
    decay_ids = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    no_decay_ids = {id(p) for g in groups if g["weight_decay"] == 0 for p in g["params"]}
    assert decay_ids.isdisjoint(no_decay_ids)

    for name, p in m2.named_parameters():
        if "norm" in name or "core_gates" in name:
            assert id(p) in no_decay_ids, f"Parameter {name} must NOT have weight decay!"
        else:
            assert id(p) in decay_ids, f"Parameter {name} should have weight decay 0.1!"

    # 17 RMSNorms (17*512 = 8,704) + 16 gates (8,208) = 16,912 params in no_decay
    no_decay_numel = sum(p.numel() for g in groups if g["weight_decay"] == 0 for p in g["params"])
    assert no_decay_numel == 17 * 512 + 8_208
    # Verify gate LR multipliers wired cleanly
    by_name = {g["group"]: g for g in groups}
    assert by_name["gates_w"]["lr_mult"] == 50.0
    assert by_name["gates_b"]["lr_mult"] == 200.0


def test_stage_presets_and_flop_matching():
    s1 = TrainConfig.for_stage("stage1")
    s2a = TrainConfig.for_stage("stage2a")
    s2b = TrainConfig.for_stage("stage2b")
    s2c = TrainConfig.for_stage("stage2c")

    assert s1.total_steps == 7_630
    assert s2a.total_steps == 1_526
    assert 2_250 <= s2b.total_steps <= 2_260  # ~2,254 steps (~295.4M tokens)
    assert s2c.total_steps == 1_526
    # Verify completed cosine decay ends at exact 10% of peak LR
    assert abs(s2a.lr_at_step(s2a.total_steps) - 1e-5) < 1e-9
    assert abs(s2b.lr_at_step(s2b.total_steps) - 1e-5) < 1e-9
    assert abs(s2c.lr_at_step(s2c.total_steps) - 1e-5) < 1e-9
