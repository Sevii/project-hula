"""Unit tests for Shrew-16M exact parameter counts, KV budgets, control modes, and checkpoint registry."""

from __future__ import annotations

import math

import torch

from models import load_model_from_ckpt
from models.shrew16.config import (
    SHREW16_CTRL_DENSE_1PASS_PARAMS,
    SHREW16_CTRL_DENSE_LOOP_PARAMS,
    SHREW16_EXACT_PARAMS,
    Shrew16ModelConfig,
    Shrew16TrainConfig,
)
from models.shrew16.model import Shrew16Transformer
from shared.optim import save_checkpoint


def test_exact_param_counts_and_kv_budgets():
    cfg = Shrew16ModelConfig()
    assert cfg.expected_param_count() == SHREW16_EXACT_PARAMS == 16_617_216
    model = Shrew16Transformer(cfg)
    assert model.count_parameters() == SHREW16_EXACT_PARAMS

    # Active block params (excl. embeddings): 5.21M at R=1, 18.49M at R=6
    assert cfg.active_block_param_count(1) == 5_213_568
    assert cfg.active_block_param_count(6) == 18_494_208

    # KV cache at B=1, BF16: 0.5 KiB/tok/layer
    # T=2048, R=6 (14 logical layers) = 14 MiB; T=4096, R=8 (18 logical layers) = 36 MiB
    assert cfg.persistent_kv_bytes(seq_len=2048, batch_size=1, n_passes=6, kv_policy="per_loop", dtype_bytes=2) == 14 * 1024 * 1024
    assert cfg.persistent_kv_bytes(seq_len=4096, batch_size=1, n_passes=8, kv_policy="per_loop", dtype_bytes=2) == 36 * 1024 * 1024
    # Loop-1 shared KV (4 distinct blocks): 4 MiB at T=2048 independent of R
    assert cfg.persistent_kv_bytes(seq_len=2048, batch_size=1, n_passes=6, kv_policy="loop1_shared", dtype_bytes=2) == 4 * 1024 * 1024
    assert cfg.persistent_kv_bytes(seq_len=2048, batch_size=1, n_passes=12, kv_policy="loop1_shared", dtype_bytes=2) == 4 * 1024 * 1024


def test_control_mode_param_counts():
    t_dense_loop = Shrew16TrainConfig.for_stage("ctrl_dense_loop")
    assert t_dense_loop.model.expected_param_count() == SHREW16_CTRL_DENSE_LOOP_PARAMS == 16_592_640
    m_dl = Shrew16Transformer(t_dense_loop.model)
    assert m_dl.count_parameters() == SHREW16_CTRL_DENSE_LOOP_PARAMS

    t_1pass = Shrew16TrainConfig.for_stage("ctrl_dense_1pass")
    assert t_1pass.model.expected_param_count() == SHREW16_CTRL_DENSE_1PASS_PARAMS == 16_670_592
    m_1p = Shrew16Transformer(t_1pass.model)
    assert m_1p.count_parameters() == SHREW16_CTRL_DENSE_1PASS_PARAMS


def test_residual_init_and_weight_decay_groups():
    cfg = Shrew16ModelConfig(
        vocab_size=256,
        d_model=128,
        d_ff=256,
        d_expert=64,
        n_routed_experts=8,
        top_k=2,
        anchor_bottleneck=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=32,
        max_seq_len=64,
        max_train_passes=8,
    )
    assert abs(cfg.residual_init_std - (0.02 / math.sqrt(36.0))) < 1e-12
    model = Shrew16Transformer(cfg)
    assert model.count_parameters() == cfg.expected_param_count()

    groups = model.param_groups(weight_decay=0.1)
    assert len(groups) == 2
    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}

    assert id(model.tok_emb.weight) in no_decay_ids
    assert id(model.final_norm.weight) in no_decay_ids
    assert model.anchor_gate is not None
    assert id(model.anchor_gate.w_up.bias) in no_decay_ids
    assert id(model.anchor_gate.w_down.weight) in decay_ids
    assert id(model.anchor_gate.w_up.weight) in decay_ids

    for blk in model.core_blocks:
        assert id(blk.attn_norm.weight) in no_decay_ids
        assert id(blk.mlp_norm.weight) in no_decay_ids
        assert id(blk.moe.w_gate) in decay_ids
        assert id(blk.moe.w_up) in decay_ids
        assert id(blk.moe.w_down) in decay_ids
        assert id(blk.moe.router.weight) in decay_ids


def test_checkpoint_roundtrip_via_registry(tmp_path):
    mcfg = Shrew16ModelConfig(
        vocab_size=256,
        d_model=64,
        d_ff=128,
        d_expert=32,
        n_routed_experts=8,
        top_k=2,
        anchor_bottleneck=16,
        n_q_heads=2,
        n_kv_heads=2,
        head_dim=32,
        max_seq_len=32,
    )
    tcfg = Shrew16TrainConfig(model=mcfg, seq_len=32, batch_tokens=64, micro_batch_size=2)
    model = Shrew16Transformer(mcfg)
    # Perturb load_balance_bias to verify persistent buffer roundtrips
    model.core_blocks[0].moe.load_balance_bias.fill_(0.25)
    opt = torch.optim.AdamW(model.param_groups(0.1), lr=4e-4)
    ckpt_p = tmp_path / "ckpt_shrew16.pt"
    save_checkpoint(ckpt_p, model, opt, tcfg, step=7, tokens_seen=448, cumulative_flops=1e9, arch="shrew16")

    loaded, meta = load_model_from_ckpt(ckpt_p, device="cpu")
    assert loaded.ARCH == "shrew16"
    assert meta["step"] == 7
    torch.testing.assert_close(loaded.core_blocks[0].moe.load_balance_bias, model.core_blocks[0].moe.load_balance_bias)

    x = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        l1, _, _ = model(x, n_passes=4)
        l2, _, _ = loaded(x, n_passes=4)
    torch.testing.assert_close(l1, l2, atol=1e-6, rtol=1e-6)
