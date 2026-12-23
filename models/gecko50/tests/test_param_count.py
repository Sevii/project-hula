"""Unit tests for Gecko-50M exact parameter count, initialization scaling, and weight decay groups."""

from __future__ import annotations

import math

from models import load_model_from_ckpt
from models.gecko50.config import GECKO50_EXACT_PARAMS, Gecko50ModelConfig, Gecko50TrainConfig
from models.gecko50.model import Gecko50Transformer
from shared.optim import save_checkpoint


def test_exact_param_count_and_kv_budget():
    cfg = Gecko50ModelConfig()
    assert cfg.expected_param_count() == GECKO50_EXACT_PARAMS == 49_162_880
    model = Gecko50Transformer(cfg)
    assert model.count_parameters() == GECKO50_EXACT_PARAMS

    # Decoding KV cache at B=1, T=1024, BF16: 8 banks = 20 MiB (1p), 14 banks = 35 MiB (2p)
    assert cfg.persistent_kv_bytes(seq_len=1024, batch_size=1, n_passes=1, dtype_bytes=2) == 20 * 1024 * 1024
    assert cfg.persistent_kv_bytes(seq_len=1024, batch_size=1, n_passes=2, dtype_bytes=2) == 35 * 1024 * 1024


def test_residual_init_scale_and_weight_decay_groups():
    cfg = Gecko50ModelConfig(vocab_size=256, d_model=128, d_ff=256, n_q_heads=4, n_kv_heads=4, head_dim=32, max_seq_len=64)
    assert abs(cfg.residual_init_std - (0.02 / math.sqrt(28.0))) < 1e-12
    model = Gecko50Transformer(cfg)

    groups = model.param_groups(weight_decay=0.1)
    assert len(groups) == 2
    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert id(model.tok_emb.weight) in no_decay_ids
    assert id(model.final_norm.weight) in no_decay_ids
    for blk in (*model.stem_blocks, *model.core_blocks, *model.output_blocks):
        assert id(blk.attn_norm.weight) in no_decay_ids
        assert id(blk.mlp_norm.weight) in no_decay_ids
        assert id(blk.wq.weight) in decay_ids
        assert id(blk.wo.weight) in decay_ids
        assert id(blk.w_down.weight) in decay_ids


def test_checkpoint_roundtrip_via_registry(tmp_path):
    import torch

    mcfg = Gecko50ModelConfig(vocab_size=256, d_model=64, d_ff=128, n_q_heads=2, n_kv_heads=2, head_dim=32, max_seq_len=32)
    tcfg = Gecko50TrainConfig(model=mcfg, seq_len=32, batch_tokens=64, micro_batch_size=2)
    model = Gecko50Transformer(mcfg)
    opt = torch.optim.AdamW(model.param_groups(0.1), lr=3e-4)
    ckpt_p = tmp_path / "ckpt_test.pt"
    save_checkpoint(ckpt_p, model, opt, tcfg, step=5, tokens_seen=320, cumulative_flops=1e9, arch="gecko50")

    loaded, meta = load_model_from_ckpt(ckpt_p, device="cpu")
    assert loaded.ARCH == "gecko50"
    assert meta["step"] == 5
    x = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        l1, _, _ = model(x, n_passes=2)
        l2, _, _ = loaded(x, n_passes=2)
    torch.testing.assert_close(l1, l2, atol=1e-6, rtol=1e-6)
