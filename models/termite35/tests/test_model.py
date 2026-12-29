"""Architecture, dark-cell shielding, torus topology, cache parity, and kill-switch tests for Termite-35M."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.termite35 import (
    TERMITE35_EXACT_PARAMS,
    Termite35ModelConfig,
    Termite35Transformer,
)
from models.termite35.model import build_torus_neighbors
from shared.muon import MuonAdamW


def tiny(**overrides) -> Termite35ModelConfig:
    base = {
        "vocab_size": 64,
        "d_model": 64,
        "n_q_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ff_prelude": 96,
        "d_ff_sync": 96,
        "d_ff_coda": 112,
        "anchor_bottleneck": 16,
        "grid_rows": 2,
        "grid_cols": 4,
        "d_cell": 32,
        "comm_rank": 8,
        "d_ff_cell": 64,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Termite35ModelConfig(**base)


def test_full_width_exact_param_count_kv_and_torus_layout():
    cfg = Termite35ModelConfig()
    assert cfg.expected_param_count() == TERMITE35_EXACT_PARAMS
    model = Termite35Transformer(cfg)
    assert model.count_parameters() == TERMITE35_EXACT_PARAMS

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    # All 4 Sync blocks have independent storage
    sync_ptrs = {blk.w_gate.weight.data_ptr() for blk in model.base.sync_core}
    assert len(sync_ptrs) == 4
    assert model.base.burrow_core is None and model.compare is None

    # Torus dimensions & 4x4 neighbor reciprocity
    assert (cfg.n_cells, cfg.n_sensory_cells, cfg.n_dark_cells, cfg.torus_dim) == (16, 8, 8, 2048)
    nbr = build_torus_neighbors(4, 4)
    for c in range(16):
        assert int(nbr[nbr[c, 0], 1]) == c and int(nbr[nbr[c, 2], 3]) == c


def test_param_groups_single_coverage_muon_3d_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Termite35Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    tr = model.torus
    spec_ids = {
        id(tr.even_w_gate),
        id(tr.even_w_up),
        id(tr.even_w_down),
        id(tr.odd_w_gate),
        id(tr.odd_w_up),
        id(tr.odd_w_down),
    }
    nodecay_ids = {id(tr.e_cell), id(tr.g_self), id(tr.g_seed), id(tr.cell_norm1), id(tr.cell_norm2), id(tr.w_cell)}
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in spec_ids:
                assert g["use_muon"] and p.ndim == 3 and math.isclose(g["lr_mult"], 0.7)
            if id(p) in nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0

    opt = MuonAdamW(groups, muon_lr=3e-3, adam_lr=4e-4)
    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        logits, _, _ = model(x, cycles=4)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith("torus."):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()


def test_dark_cell_prompt_shielding_and_wave_propagation():
    torch.manual_seed(5)
    model = Termite35Transformer(tiny()).eval()
    c_seed = torch.randn(1, 8, 8, 32)
    k1, v1 = torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16)
    k2, v2 = torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16)
    cos = model.base.rope_cos[:, :, :8, :]
    sin = model.base.rope_sin[:, :, :8, :]

    with torch.no_grad():
        # Under sever_channels, dark cells (4..7) never see (K_mem, V_mem) even after 4 ticks
        s1, s2 = c_seed.clone(), c_seed.clone()
        for tk in range(4):
            s1 = model.torus.step(
                s1, c_seed, k1, v1, cos, sin,
                tick=tk, torus_mode="sever_channels", swiglu_backend="torch",
                block_mask=None, dense_mask=None, is_cached=False, start_pos=0,
            )
            s2 = model.torus.step(
                s2, c_seed, k2, v2, cos, sin,
                tick=tk, torus_mode="sever_channels", swiglu_backend="torch",
                block_mask=None, dense_mask=None, is_cached=False, start_pos=0,
            )
        assert not torch.equal(s1[:, :, :4, :], s2[:, :, :4, :])
        torch.testing.assert_close(s1[:, :, 4:, :], s2[:, :, 4:, :], rtol=0.0, atol=0.0)

        # Under normal torus mode, sensory waves DO reach dark cells (4..7) by tick 1
        n1 = model.torus.step(
            c_seed, c_seed, k1, v1, cos, sin,
            tick=0, torus_mode="normal", swiglu_backend="torch",
            block_mask=None, dense_mask=None, is_cached=False, start_pos=0,
        )
        n2 = model.torus.step(
            c_seed, c_seed, k2, v2, cos, sin,
            tick=0, torus_mode="normal", swiglu_backend="torch",
            block_mask=None, dense_mask=None, is_cached=False, start_pos=0,
        )
        assert not torch.equal(n1[:, :, 4:, :], n2[:, :, 4:, :])


def test_asymmetric_prefill_cached_decode_and_doc_isolation():
    torch.manual_seed(7)
    model = Termite35Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 14))

    for cyc in (0, 2, 4, 6):
        with torch.no_grad():
            full = model(ids, cycles=cyc, intra_doc_mask=False)[0]
            kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
            assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
            last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
            torch.testing.assert_close(last, full[:, -1:], atol=1e-5, rtol=1e-5)

    gen = model.generate_asymmetric(ids[:, :8], max_new_tokens=4, cycles_answer=4, compare_options=None)
    assert gen.shape[0] == 1 and 1 <= gen.shape[1] <= 4
    with pytest.raises(ValueError, match="compare_options"):
        model.generate_asymmetric(ids[:, :8], max_new_tokens=1, cycles_answer=4, compare_options={"bad": True})

    # Packed-document isolation
    ids_pack = torch.randint(2, 64, (3, 24))
    ids_pack[0, 9] = 1
    ids_pack[1, 9:] = ids_pack[0, 9:]
    ids_pack[2, :16] = ids_pack[0, :16]
    with torch.no_grad():
        logits = model(ids_pack, cycles=4, intra_doc_mask=True)[0]
        torch.testing.assert_close(logits[0, 10:], logits[1, 10:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logits[0, :16], logits[2, :16], atol=1e-5, rtol=1e-5)


def test_checkpointing_gradient_parity_and_kill_switches():
    torch.manual_seed(11)
    ref = Termite35Transformer(tiny(grad_checkpoint_burrow=False)).train()
    ckp = Termite35Transformer(tiny(grad_checkpoint_burrow=True)).train()
    ckp.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for m in (ref, ckp):
        logits, _, _ = m(x, cycles=4)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()

    for (_, p1), (_, p2) in zip(ref.named_parameters(), ckp.named_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)

    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=4, return_diagnostics=True)
        assert diag is not None
        assert diag["sensory_rms"] > 0 and diag["dark_rms"] > 0
        assert diag["dark_exit_weight_share"] == pytest.approx(0.5, abs=1e-5)

        for mode in ("sever_channels", "mean_field_collapse", "zero_dark_cells"):
            alt, _, _ = ref(x, cycles=4, torus_mode=mode)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)
