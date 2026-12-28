"""Verify Gecko-50M pass curriculum, FLOP matching, and 5-domain batch stratification."""

from __future__ import annotations

import random

from models.gecko50.config import Gecko50ModelConfig, Gecko50TrainConfig
from shared.data import _largest_remainder_counts


def test_curriculum_fractions_and_average_passes():
    cfg = Gecko50TrainConfig.for_stage("gecko50", pilot_scale=1.0)
    rng = random.Random(1337)
    passes = [cfg.passes_for_step(s, rng) for s in range(cfg.total_steps)]

    n_10 = int(0.10 * cfg.total_steps)
    # First 10% strictly 1-pass
    assert all(p == 1 for p in passes[: n_10 - 1])
    # Final 10% strictly 2-pass
    assert all(p == 2 for p in passes[-n_10 + 1 :])
    # Middle 80% roughly 50/50 -> overall average very close to 1.5 passes (11.0 blocks)
    mean_p = sum(passes) / len(passes)
    assert 1.47 <= mean_p <= 1.53, f"Expected curriculum mean passes ~1.50, got {mean_p:.4f}"


def test_ctrl_nonlooped_is_exact_flop_match():
    g_cfg = Gecko50TrainConfig.for_stage("gecko50", pilot_scale=1.0)
    c_cfg = Gecko50TrainConfig.for_stage("ctrl_nonlooped", pilot_scale=1.0)

    g_flops = g_cfg.model.training_flops_per_token(1_024) * g_cfg.total_tokens
    c_flops = c_cfg.model.training_flops_per_token(1_024) * c_cfg.total_tokens
    assert abs(g_flops - c_flops) / g_flops < 1e-4
    # Control always runs 1 pass
    rng = random.Random(0)
    assert all(c_cfg.passes_for_step(s, rng) == 1 for s in range(0, c_cfg.total_steps, 500))


def test_five_domain_exact_64_seq_stratification():
    cfg = Gecko50TrainConfig.for_stage("gecko50")
    w = cfg.domain_weights
    counts = _largest_remainder_counts(list(w.values()), 64)
    assert dict(zip(w.keys(), counts, strict=True)) == {
        "prose": 35,
        "code": 13,
        "lua": 3,
        "math_synth": 9,
        "prontoqa": 4,
    }


def test_diagnostics_report_p2_refinement():
    import torch
    from models.gecko50.model import Gecko50Transformer

    mcfg = Gecko50ModelConfig(vocab_size=128, d_model=64, d_ff=128, n_q_heads=2, n_kv_heads=2, head_dim=32, n_core_blocks=2, max_seq_len=32)
    model = Gecko50Transformer(mcfg).eval()
    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        _, diag = model.forward_hidden(x, n_passes=2, collect_diagnostics=True)
    assert diag is not None
    assert diag["n_passes"] == 2
    assert len(diag["pass_rms"]) == 2
    assert diag["p2_rel_delta"] > 0.0
    assert -1.0 <= diag["p2_cosine"] <= 1.0
