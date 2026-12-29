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
    build_torus_layout,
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

    # Torus dimensions, depth triple, cell_norm1 shape & 4x4 neighbor reciprocity across both layouts
    assert (cfg.n_cells, cfg.n_sensory_cells, cfg.n_dark_cells, cfg.torus_dim) == (16, 8, 8, 2048)
    assert cfg.depth_triple == (6, 8, 10)
    assert model.torus.cell_norm1.shape == (8, 128)
    assert model.torus.w_scatter.weight.shape == (8 * 128, 512)

    nbr_base, hops_base = build_torus_layout(4, 4, 8, "half_rows")
    nbr_deep, hops_deep = build_torus_layout(4, 4, 8, "deep_interior")
    for nbr in (build_torus_neighbors(4, 4), nbr_base, nbr_deep):
        for c in range(16):
            assert int(nbr[nbr[c, 0], 1]) == c and int(nbr[nbr[c, 2], 3]) == c
    assert hops_base[:8].tolist() == [0] * 8 and hops_base[8:].tolist() == [1] * 8
    assert hops_deep[:8].tolist() == [0] * 8
    assert sorted(hops_deep[8:].tolist()) == [1, 1, 1, 1, 1, 1, 2, 2]

    deep_model = Termite35Transformer(Termite35ModelConfig(torus_layout="deep_interior"))
    assert deep_model.count_parameters() == TERMITE35_EXACT_PARAMS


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
            if name.startswith("torus.") and not any(
                name.endswith(s) for s in ("w_scatter.weight", "w_gather.weight", "q_sense_norm.weight")
            ):
                row_norms = p.grad.reshape(p.shape[0], -1).abs().sum(dim=-1)
                assert bool((row_norms > 0).all().item()), f"Dead cell rows in {name} at step {step_idx}"
        opt.step()


def test_dark_cell_end_to_end_prompt_shielding_and_deep_interior_multihop():
    torch.manual_seed(5)
    # 1. End-to-end prompt shielding under sever_channels: changing the ENTIRE prompt leaves dark cells bit-identical!
    for layout in ("half_rows", "deep_interior"):
        model = Termite35Transformer(tiny(torus_layout=layout)).eval()
        x1 = torch.randint(2, 64, (1, 10))
        x2 = (x1 + 17) % 60 + 2
        captured: list[torch.Tensor] = []

        orig_gather = model.torus.gather

        def spy_gather(c_state, *, torus_mode):
            captured.append(c_state.detach().clone())
            return orig_gather(c_state, torus_mode=torus_mode)

        model.torus.gather = spy_gather  # type: ignore[method-assign]
        try:
            with torch.no_grad():
                model(x1, cycles=4, torus_mode="sever_channels", intra_doc_mask=False)
                model(x2, cycles=4, torus_mode="sever_channels", intra_doc_mask=False)
        finally:
            model.torus.gather = orig_gather  # type: ignore[method-assign]

        s1, s2 = captured[0], captured[1]
        ns = model.cfg.n_sensory_cells
        assert not torch.equal(s1[:, :, :ns, :], s2[:, :, :ns, :])
        torch.testing.assert_close(s1[:, :, ns:, :], s2[:, :, ns:, :], rtol=0.0, atol=0.0)

    # 2. Multi-hop wave propagation in deep_interior: hop-2 dark cells are untouched at tick 0 (cycles=1)
    #    and receive prompt signal ONLY starting at tick 1 (cycles=2)!
    deep = Termite35Transformer(tiny(torus_layout="deep_interior")).eval()
    hops = deep.torus.cell_hop_distances
    hop1_idx = (hops == 1).nonzero(as_tuple=False).flatten()
    hop2_idx = (hops >= 2).nonzero(as_tuple=False).flatten()
    assert len(hop1_idx) == 3 and len(hop2_idx) == 1

    x1 = torch.randint(2, 64, (1, 10))
    x2 = (x1 + 23) % 60 + 2
    orig_gather = deep.torus.gather

    def capture_state(inp: torch.Tensor, cycles: int) -> torch.Tensor:
        buf: list[torch.Tensor] = []

        def _spy(c_state, *, torus_mode):
            buf.append(c_state.detach().clone())
            return orig_gather(c_state, torus_mode=torus_mode)

        deep.torus.gather = _spy  # type: ignore[method-assign]
        try:
            with torch.no_grad():
                deep(inp, cycles=cycles, torus_mode="normal", intra_doc_mask=False)
        finally:
            deep.torus.gather = orig_gather  # type: ignore[method-assign]
        return buf[0]

    st1_c1 = capture_state(x1, cycles=1)
    st2_c1 = capture_state(x2, cycles=1)
    assert not torch.equal(st1_c1[:, :, hop1_idx, :], st2_c1[:, :, hop1_idx, :])
    torch.testing.assert_close(st1_c1[:, :, hop2_idx, :], st2_c1[:, :, hop2_idx, :], rtol=0.0, atol=0.0)

    st1_c2 = capture_state(x1, cycles=2)
    st2_c2 = capture_state(x2, cycles=2)
    assert not torch.equal(st1_c2[:, :, hop2_idx, :], st2_c2[:, :, hop2_idx, :])


def test_mean_field_preserves_opp_dir_and_fp32_wave_autocast_and_active_mask(monkeypatch):
    torch.manual_seed(13)
    model = Termite35Transformer(tiny()).eval()

    # 1. When all cells emit identical messages across cell index, mean_field_collapse == normal (opp_dir preserved!)
    with torch.no_grad():
        tr = model.torus
        tr.w_q_sense.zero_()
        tr.w_o_sense.zero_()
        tr.w_send.copy_(tr.w_send[:1].expand_as(tr.w_send))
        c_uniform = torch.randn(1, 6, 1, model.cfg.d_cell).expand(1, 6, model.cfg.n_cells, model.cfg.d_cell).clone()
        k = torch.randn(1, model.cfg.n_kv_heads, 6, model.cfg.head_dim)
        v = torch.randn(1, model.cfg.n_kv_heads, 6, model.cfg.head_dim)
        cos = model.base.rope_cos[:, :, :6, :]
        sin = model.base.rope_sin[:, :, :6, :]
        out_norm = tr.step(
            c_uniform, c_uniform, k, v, cos, sin,
            tick=0, torus_mode="normal", swiglu_backend="torch",
            block_mask=None, dense_mask=None, is_cached=False, start_pos=0,
        )
        out_mf = tr.step(
            c_uniform, c_uniform, k, v, cos, sin,
            tick=0, torus_mode="mean_field_collapse", swiglu_backend="torch",
            block_mask=None, dense_mask=None, is_cached=False, start_pos=0,
        )
        torch.testing.assert_close(out_mf, out_norm, rtol=1e-6, atol=1e-6)

    # 2. Wave projections stay strictly FP32 even inside CPU BF16 autocast
    model_ac = Termite35Transformer(tiny()).eval()
    wave_dtypes: dict[str, torch.dtype] = {}
    orig_einsum = torch.einsum

    def spy_einsum(eq, *ops):
        out = orig_einsum(eq, *ops)
        if eq in ("btcd,ckrd->btckr", "btcm,cdm->btcd"):
            wave_dtypes[eq] = out.dtype
        return out

    monkeypatch.setattr(torch, "einsum", spy_einsum)
    x = torch.randint(2, 64, (1, 10))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        model_ac(x, cycles=2, intra_doc_mask=False)
    assert wave_dtypes == {
        "btcd,ckrd->btckr": torch.float32,
        "btcm,cdm->btcd": torch.float32,
    }
    monkeypatch.setattr(torch, "einsum", orig_einsum)

    # 3. Diagnostics & routing_diagnostics respect active_mask (masked suffix tokens have zero effect)
    x_a = torch.randint(2, 64, (2, 12))
    x_b = x_a.clone()
    x_b[:, 7:] = (x_b[:, 7:] + 19) % 60 + 2
    mask = torch.zeros((2, 12), dtype=torch.bool)
    mask[:, :7] = True

    with torch.no_grad():
        _, _, d_a = model_ac.forward_hidden(
            x_a, cycles=4, return_diagnostics=True, active_mask=mask, intra_doc_mask=False
        )
        _, _, d_b = model_ac.forward_hidden(
            x_b, cycles=4, return_diagnostics=True, active_mask=mask, intra_doc_mask=False
        )
        assert d_a is not None and d_b is not None
        for key in d_a:
            if isinstance(d_a[key], float):
                assert d_a[key] == pytest.approx(d_b[key], rel=1e-6, abs=1e-6), key
            else:
                assert d_a[key] == d_b[key], key

        r_a = model_ac.routing_diagnostics(x_a, mask)
        r_b = model_ac.routing_diagnostics(x_b, mask)
        assert r_a.keys() == r_b.keys()
        for key in r_a:
            assert r_a[key] == pytest.approx(r_b[key], rel=1e-6, abs=1e-6), key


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
