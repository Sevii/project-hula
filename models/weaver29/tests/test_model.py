"""Architecture, FSQ snap-to-grid STE, cached tape reader, cache parity, and kill-switch tests for Weaver-29M."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.weaver29 import (
    WEAVER29_CTC_EXACT_PARAMS,
    WEAVER29_EXACT_PARAMS,
    FSQOpcodeTapeGear,
    Weaver29ModelConfig,
    Weaver29Transformer,
)
from shared.kernels.registry import KernelConfig
from shared.muon import MuonAdamW


def tiny(**overrides) -> Weaver29ModelConfig:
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
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "d_expert": 32,
        "top_k": 2,
        "n_fsq_groups": 4,
        "fsq_group_dim": 4,
        "max_tape_steps": 16,
        "n_tape_heads": 2,
        "tape_head_dim": 16,
        "d_ff_sym": 96,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Weaver29ModelConfig(**base)


def test_full_width_exact_param_counts_kv_and_shared_sync():
    cfg = Weaver29ModelConfig()
    assert cfg.expected_param_count() == WEAVER29_EXACT_PARAMS
    model = Weaver29Transformer(cfg)
    assert model.count_parameters() == WEAVER29_EXACT_PARAMS
    assert len(model.base.sync_core) == 1
    assert model.compare is None
    assert model.fsq_gear.w_ctc_bridge is None

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    cfg_ctc = Weaver29ModelConfig(use_ctc_bridge=True)
    assert cfg_ctc.expected_param_count() == WEAVER29_CTC_EXACT_PARAMS
    model_ctc = Weaver29Transformer(cfg_ctc)
    assert model_ctc.count_parameters() == WEAVER29_CTC_EXACT_PARAMS


def test_fsq_grid_byte_packing_ste_and_ctc_bridge():
    torch.manual_seed(0)
    model = Weaver29Transformer(tiny(use_ctc_bridge=True)).train()
    pa = (torch.randn(2, 8, 64) * 2.5).requires_grad_(True)
    sym_vec, k_c, v_c, z_snap = model.fsq_gear.emit_step(pa, step_idx=0, fsq_mode="fsq", corrupt_step=2)

    # Every snapped coordinate lies strictly on {-1.5, -0.5, +0.5, +1.5}
    grid = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    assert (z_snap.unsqueeze(-1) - grid).abs().min(dim=-1).values.max().item() < 1e-6

    # Byte opcodes cover [0, 255] cleanly
    codes = FSQOpcodeTapeGear.pack_opcodes(z_snap, 4, 4)
    assert codes.shape == (2, 8, 4) and codes.min().item() >= 0 and codes.max().item() <= 255

    # STE passes smooth non-zero gradients right through discrete rounding
    (sym_vec.square().mean() + k_c.square().mean() + v_c.square().mean()).backward()
    assert pa.grad is not None and torch.isfinite(pa.grad).all() and pa.grad.abs().sum().item() > 0

    # CTC bridge works when enabled, raises cleanly when disabled
    x = torch.randint(2, 64, (2, 8))
    _, _, diag = model(x, cycles=4, return_tape=True)
    assert diag is not None and diag["sym_tape"].shape == (2, 8, 4, 64)
    ctc = model.ctc_logits(diag["sym_tape"])
    assert ctc.shape == (2, 8, 4, 64) and torch.isfinite(ctc).all()

    no_ctc = Weaver29Transformer(tiny(use_ctc_bridge=False))
    with pytest.raises(RuntimeError, match="use_ctc_bridge=True"):
        no_ctc.ctc_logits(diag["sym_tape"])


def test_param_groups_single_coverage_muon_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Weaver29Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    fg = model.fsq_gear
    adam_decay_ids = {id(fg.w_to_fsq.weight), id(fg.w_from_fsq.weight), id(fg.w_write.weight)}
    nodecay_ids = {id(fg.fsq_scale), id(fg.fsq_shift), id(fg.e_step), id(fg.tape_norm.weight), id(fg.w_write.bias)}
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in adam_decay_ids:
                assert not g["use_muon"] and math.isclose(g["weight_decay"], 0.1)
            if id(p) in nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0

    opt = MuonAdamW(groups, muon_lr=3e-3, adam_lr=4e-4)
    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, _, _ = model(x, cycles=4, track_load=True)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith("fsq_gear."):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        # Every single row of continuous Fourier step projection e_step must receive gradient (zero dead OOD rows)
        e_row_grads = model.fsq_gear.e_step.grad.abs().sum(dim=-1)
        assert bool((e_row_grads > 0).all().item()), f"Dead e_step rows: {(e_row_grads == 0).nonzero().tolist()}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6

    # Verify OOD step keys beyond max_train_cycles are trained, finite, smooth, and distinct
    k12 = model.fsq_gear.step_key_for(12, torch.float32)
    k20 = model.fsq_gear.step_key_for(20, torch.float32)
    k27 = model.fsq_gear.step_key_for(27, torch.float32)
    for k in (k12, k20, k27):
        assert torch.isfinite(k).all() and k.abs().sum().item() > 0.0
    assert not torch.allclose(k12, k20) and not torch.allclose(k20, k27)


def test_asymmetric_prefill_cached_decode_ood_stretch_and_doc_isolation():
    torch.manual_seed(7)
    model = Weaver29Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 14))

    # Includes OOD cycle count C=20 > max_tape_steps=16 to verify safe step-key clamping
    for cyc in (0, 2, 4, 20):
        with torch.no_grad():
            full = model(ids, cycles=cyc, intra_doc_mask=False)[0]
            kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
            assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
            last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
            torch.testing.assert_close(last, full[:, -1:], atol=1e-5, rtol=1e-5)

    gen = model.generate_asymmetric(
        ids[:, :8], max_new_tokens=4, cycles_answer=4, gear="compare", compare_options=None
    )
    assert gen.shape[0] == 1 and 1 <= gen.shape[1] <= 4
    with pytest.raises(ValueError, match="compare_options"):
        model.generate_asymmetric(ids[:, :8], max_new_tokens=1, cycles_answer=4, compare_options={"bad": True})
    with pytest.raises(ValueError, match="does not support gear"):
        model.generate_asymmetric(ids[:, :8], max_new_tokens=1, cycles_answer=4, gear="skip")
    with pytest.raises(ValueError, match="does not support gear"):
        model(ids[:, :8], cycles=4, gear="skip")

    # Packed-document isolation (uncached AND cached prefill + decode + multi-chunk!)
    ids_pack = torch.randint(2, 64, (3, 24))
    ids_pack[0, 9] = 1
    ids_pack[1, 9:] = ids_pack[0, 9:]
    ids_pack[2, :16] = ids_pack[0, :16]
    with torch.no_grad():
        logits = model(ids_pack, cycles=4, intra_doc_mask=True)[0]
        torch.testing.assert_close(logits[0, 10:], logits[1, 10:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logits[0, :16], logits[2, :16], atol=1e-5, rtol=1e-5)

        # Cached single-shot isolation
        kv_single = model.make_cache(batch_size=3, max_seq_len=32, dtype=torch.float32, device="cpu")
        cached_single = model(ids_pack, cycles=4, cache=kv_single, intra_doc_mask=True)[0]
        torch.testing.assert_close(cached_single[0, 10:], cached_single[1, 10:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cached_single, logits, atol=1e-5, rtol=1e-5)

        # Cached asymmetric prefill + last-token decode isolation
        kv_asym = model.make_cache(batch_size=3, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(ids_pack[:, :-1], cycles=0, cache=kv_asym, prefix_only=True, intra_doc_mask=True)
        cached_last = model(ids_pack[:, -1:], cycles=4, cache=kv_asym, intra_doc_mask=True)[0]
        torch.testing.assert_close(cached_last[0], cached_last[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cached_last, logits[:, -1:], atol=1e-5, rtol=1e-5)

        # Cached multi-chunk decode across EOS boundary
        kv_chunk = model.make_cache(batch_size=3, max_seq_len=32, dtype=torch.float32, device="cpu")
        c0 = model(ids_pack[:, :7], cycles=4, cache=kv_chunk, intra_doc_mask=True)[0]
        c1 = model(ids_pack[:, 7:15], cycles=4, cache=kv_chunk, intra_doc_mask=True)[0]
        c2 = model(ids_pack[:, 15:], cycles=4, cache=kv_chunk, intra_doc_mask=True)[0]
        cached_chunks = torch.cat((c0, c1, c2), dim=1)
        torch.testing.assert_close(cached_chunks[0, 10:], cached_chunks[1, 10:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cached_chunks, logits, atol=1e-5, rtol=1e-5)

        # Negative control: intra_doc_mask=False leaks across documents when cached
        kv_unmasked = model.make_cache(batch_size=3, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(ids_pack[:, :-1], cycles=0, cache=kv_unmasked, prefix_only=True, intra_doc_mask=False)
        cached_unmasked = model(ids_pack[:, -1:], cycles=4, cache=kv_unmasked, intra_doc_mask=False)[0]
        assert not torch.allclose(cached_unmasked[0], cached_unmasked[1], atol=1e-4)


def test_checkpointing_gradient_load_parity_and_kill_switches():
    torch.manual_seed(11)
    ref = Weaver29Transformer(tiny(grad_checkpoint_burrow=False)).train()
    ckp = Weaver29Transformer(tiny(grad_checkpoint_burrow=True)).train()
    ckp.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for m in (ref, ckp):
        m.reset_load_stats()
        logits, _, _ = m(x, cycles=4, track_load=True)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()

    for (_, p1), (_, p2) in zip(ref.named_parameters(), ckp.named_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)

    expected_loads = 4 * 2 * 10 * 2
    assert ref.base.burrow_core.moe._load_total.item() == expected_loads
    assert ckp.base.burrow_core.moe._load_total.item() == expected_loads

    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=4, return_diagnostics=True)
        assert diag is not None
        assert "fsq_outer_bin_frac" in diag and "fsq_unique_codes_per_group" in diag
        assert diag["fsq_unique_codes_per_group"] >= 1.0

        for kw in (
            {"fsq_mode": "continuous_bypass"},
            {"fsq_mode": "corrupt_tape_step", "corrupt_step": 1},
            {"collapse_lanes": True},
        ):
            alt, _, _ = ref(x, cycles=4, **kw)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)


def test_checkpointed_tape_memory_linear_and_ctc_ckpt_parity():
    torch.manual_seed(23)
    cfg = tiny(grad_checkpoint_burrow=True, use_ctc_bridge=True)
    ckp = Weaver29Transformer(cfg).train()
    ref = Weaver29Transformer(tiny(grad_checkpoint_burrow=False, use_ctc_bridge=True)).train()
    ref.load_state_dict(ckp.state_dict())

    b, t, cycles = 2, 8, 6
    x = torch.randint(2, 64, (b, t))
    y = torch.randint(2, 64, (b, t))

    # Inspect saved tensors during checkpointed forward: NO stacked [B, T, H_t, c, D_t] tape prefix may survive!
    saved_shapes: list[tuple[int, ...]] = []

    def _pack(tensor: torch.Tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        logits, _, _ = ckp(x, cycles=cycles)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()

    stacked_tape_shapes = [
        sh
        for sh in saved_shapes
        if len(sh) == 5
        and sh[:3] == (b, t, cfg.n_tape_heads)
        and sh[4] == cfg.tape_head_dim
        and sh[3] >= 2
    ]
    assert not stacked_tape_shapes, f"Found quadratic stacked tape tensors saved outside checkpoint: {stacked_tape_shapes}"

    # Verify checkpointed vs uncheckpointed gradient parity when return_tape=True + ctc_logits() is active
    ckp.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    for m in (ref, ckp):
        lg, _, diag = m(x, cycles=4, return_tape=True)
        assert diag is not None and "sym_tape" in diag
        ctc_lg = m.ctc_logits(diag["sym_tape"])
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1)) + 0.05 * ctc_lg.square().mean()
        loss.backward()
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), ckp.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)


def test_ref_cross_entropy_and_active_mask_fsq_diagnostics():
    torch.manual_seed(31)
    cfg = tiny()
    m_ref = Weaver29Transformer(cfg, KernelConfig(overrides={"cross_entropy": "ref"})).eval()
    m_torch = Weaver29Transformer(cfg, KernelConfig(overrides={"cross_entropy": "torch"})).eval()
    m_torch.load_state_dict(m_ref.state_dict())

    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    with torch.no_grad():
        lg_ref, loss_ref, _ = m_ref(x, targets=y, cycles=4)
        lg_torch, loss_torch, _ = m_torch(x, targets=y, cycles=4)
        assert loss_ref is not None and loss_torch is not None
        torch.testing.assert_close(loss_ref, loss_torch, atol=1e-5, rtol=1e-5)
        expected_ce = F.cross_entropy(lg_ref.float().reshape(-1, lg_ref.size(-1)), y.reshape(-1))
        torch.testing.assert_close(loss_ref, expected_ce, atol=1e-5, rtol=1e-5)

    # FSQ & lane diagnostics must strictly ignore inactive tokens under active_mask
    prefix = torch.randint(2, 64, (2, 6))
    suffix_a = torch.full((2, 6), 5, dtype=torch.long)
    suffix_b = torch.randint(2, 64, (2, 6))
    x_a = torch.cat((prefix, suffix_a), dim=1)
    x_b = torch.cat((prefix, suffix_b), dim=1)
    mask = torch.zeros((2, 12), dtype=torch.bool)
    mask[:, :6] = True

    with torch.no_grad():
        _, _, d_a = m_torch(x_a, cycles=4, return_diagnostics=True, active_mask=mask, intra_doc_mask=False)
        _, _, d_b = m_torch(x_b, cycles=4, return_diagnostics=True, active_mask=mask, intra_doc_mask=False)
        assert d_a is not None and d_b is not None
        for key in (
            "fsq_outer_bin_frac",
            "fsq_step_change_rate",
            "fsq_unique_codes_per_group",
            "lane_mean_offdiag_cos",
            "lane_rms_min",
            "lane_rms_max",
            "h_sync_rms",
            "pooled_rms",
            "burrow_last_rel_delta",
            "burrow_mean_switch_rate",
        ):
            assert d_a[key] == pytest.approx(d_b[key], abs=1e-6), f"Mismatch in {key}: {d_a[key]} vs {d_b[key]}"

        r_a = m_torch.routing_diagnostics(x_a, mask)
        r_b = m_torch.routing_diagnostics(x_b, mask)
        for key in r_a:
            assert r_a[key] == pytest.approx(r_b[key], abs=1e-6), f"routing_diagnostics mismatch in {key}"

        # Empty active_mask must return finite zeros without NaN
        empty = torch.zeros((2, 12), dtype=torch.bool)
        _, _, d_empty = m_torch(x_a, cycles=4, return_diagnostics=True, active_mask=empty, intra_doc_mask=False)
        assert d_empty is not None
        assert d_empty["fsq_unique_codes_per_group"] == 0.0
        assert math.isfinite(d_empty["fsq_outer_bin_frac"]) and math.isfinite(d_empty["lane_mean_offdiag_cos"])
