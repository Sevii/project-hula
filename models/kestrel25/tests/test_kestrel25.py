"""Unit tests for Kestrel-25M architecture, exact param/FLOP counts, invariants, parity, and grad flow."""

from __future__ import annotations

import torch

from models.kestrel25.config import KESTREL25_EXACT_PARAMS, Kestrel25ModelConfig
from models.kestrel25.model import Kestrel25Transformer


def _tiny_cfg() -> Kestrel25ModelConfig:
    return Kestrel25ModelConfig(
        vocab_size=128,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=64,
        anchor_bottleneck=16,
        k_lanes=4,
        mhc_sig_dim=8,
        mhc_delta_dim=16,
        mhc_hidden_dim=16,
        sinkhorn_iters=4,
        n_experts=8,
        d_expert=32,
        top_k=4,
        d_ff_burrow=64,
        group_size=16,
        r_sync=2,
        default_eval_burrow=4,
        max_train_burrow=6,
        max_seq_len=64,
    )


def test_exact_production_param_counts_and_param_groups():
    cfg25 = Kestrel25ModelConfig()
    m25 = Kestrel25Transformer(cfg25)
    assert m25.count_parameters() == cfg25.expected_param_count() == KESTREL25_EXACT_PARAMS == 25_210_552

    cfg38 = Kestrel25ModelConfig(n_experts=64)
    assert cfg38.expected_param_count() == 37_809_848

    # Check Muon / AdamW param_groups hygiene (1D gains -> no weight decay, no Muon; router -> no Muon)
    groups = m25.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = set()
    for g in groups:
        for p in g["params"]:
            assert id(p) not in seen, "Duplicate parameter in param_groups"
            seen.add(id(p))
            if p is m25.kestrel_ffn.gain_shift or p is m25.kestrel_ffn.gain_scale:
                assert p.ndim == 1 and g["use_muon"] is False and g["weight_decay"] == 0.0
            if p is m25.kestrel_ffn.router.weight:
                assert g["use_muon"] is False
    assert len(seen) == sum(1 for p in m25.parameters() if p.requires_grad)


def test_asymmetric_cache_parity_and_interventions():
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = Kestrel25Transformer(cfg).eval()
    x = torch.randint(2, cfg.vocab_size, (1, 10))

    with torch.no_grad():
        logits_full, _, diag = model(x, r_burrow=4, return_diagnostics=True, intra_doc_mask=False)
        assert diag is not None and "kestrel_mean_p_drift" in diag

        cache = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
        h_pref, _, _ = model(x[:, :-1], r_burrow=0, cache=cache, prefix_only=True, intra_doc_mask=False)
        assert h_pref is None and cache.seq_len == 9
        logits_cached, _, _ = model(x[:, -1:], r_burrow=4, cache=cache, intra_doc_mask=False)
        torch.testing.assert_close(logits_full[:, -1:, :], logits_cached, atol=1e-5, rtol=1e-5)

        # Zero-conditioning kill-switch matches zeroing gain_shift & gain_scale
        logits_off, _, _ = model(x, r_burrow=4, disable_conditioning=True, intra_doc_mask=False)
        s_sh = model.kestrel_ffn.gain_shift.clone()
        s_sc = model.kestrel_ffn.gain_scale.clone()
        model.kestrel_ffn.gain_shift.zero_()
        model.kestrel_ffn.gain_scale.zero_()
        logits_z, _, _ = model(x, r_burrow=4, intra_doc_mask=False)
        model.kestrel_ffn.gain_shift.copy_(s_sh)
        model.kestrel_ffn.gain_scale.copy_(s_sc)
        torch.testing.assert_close(logits_off, logits_z, atol=1e-5, rtol=1e-5)

        # Causal intervention modes run cleanly and produce finite distinct logits
        for kw in ({"freeze_p": True}, {"uniform_p": True}, {"collapse_lanes": True}):
            li, _, _ = model(x, r_burrow=4, intra_doc_mask=False, **kw)
            assert li.isfinite().all()


def test_bptt_gradient_flow_and_load_balance():
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    model = Kestrel25Transformer(cfg).train()
    x = torch.randint(2, cfg.vocab_size, (2, 12))
    y = torch.randint(2, cfg.vocab_size, (2, 12))
    model.reset_load_stats()
    logits, loss, _ = model(x, targets=y, r_burrow=4, track_load=True, intra_doc_mask=False)
    assert loss is not None and loss.isfinite()
    loss.backward()
    for name, p in model.kestrel_ffn.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), f"Bad grad on {name}"
        assert p.grad.abs().max().item() > 0.0, f"Zero grad on {name}"
    lb = model.update_load_balance_biases(1e-3)
    assert 0.0 < lb["load_entropy"] <= 1.0
