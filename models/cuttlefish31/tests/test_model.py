"""Architecture, damped Householder contraction, 2x Sync alternation, BF16 & kill-switch tests for Cuttlefish-31M."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.cuttlefish31 import (
    CUTTLEFISH31_EXACT_PARAMS,
    Cuttlefish31ModelConfig,
    Cuttlefish31Transformer,
)
from shared.kernels.registry import KernelConfig
from shared.muon import MuonAdamW


def tiny(**overrides) -> Cuttlefish31ModelConfig:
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
        "k_lanes": 4,
        "n_op_groups": 4,
        "op_dim": 8,
        "op_rank": 2,
        "op_comp_hidden": 32,
        "d_ff_op": 128,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Cuttlefish31ModelConfig(**base)


def test_full_width_exact_param_count_kv_depth_triple_and_2x_sync():
    cfg = Cuttlefish31ModelConfig()
    assert cfg.expected_param_count() == CUTTLEFISH31_EXACT_PARAMS
    assert cfg.depth_triple == (6, 9, 12)
    assert cfg.sync_blocks == 2
    model = Cuttlefish31Transformer(cfg)
    assert model.count_parameters() == CUTTLEFISH31_EXACT_PARAMS
    assert len(model.base.sync_core) == 2
    assert len(model.base.sync_anchor) == 2
    assert model.compare is None
    assert model.base.burrow_core.mhc is not None
    assert model._sync_block(0) is model.base.sync_core[0]
    assert model._sync_block(1) is model.base.sync_core[1]
    assert model._sync_block(2) is model.base.sync_core[0]
    assert model._sync_block(3) is model.base.sync_core[1]

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    # FP32 fast-weight state footprint: 4 x 64 x 64 x 4B == 64.0 KiB/token (retained under BF16 autocast)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        m_ops = model.fast_op.init_operators(torch.randn(1, 4, cfg.d_model))
        assert m_ops.dtype == torch.float32
        assert m_ops.numel() * m_ops.element_size() // 4 == 64 * 1024


def test_damped_householder_identity_contraction_and_freeze_c1():
    torch.manual_seed(0)
    model = Cuttlefish31Transformer(tiny()).eval()
    fo = model.fast_op

    with torch.no_grad():
        m_mat = fo.init_operators(torch.randn(1, 2, 64))
        eye = torch.eye(fo.op_dim).view(1, 1, 1, fo.op_dim, fo.op_dim)
        for step_i in range(30):
            u = F.normalize(torch.randn(1, 2, 4, fo.op_dim), dim=-1)
            v = F.normalize(torch.randn(1, 2, 4, fo.op_dim), dim=-1)
            beta = torch.rand(1, 2, 4, 1) if step_i < 24 else torch.full((1, 2, 4, 1), 1.0 if step_i % 2 == 0 else 0.5)
            m_fast = fo.damped_householder_update(m_mat, u, v, beta)
            h_u = eye - (2.0 * beta).unsqueeze(-1) * torch.einsum("btgi,btgj->btgij", u, u)
            h_v = eye - (2.0 * beta).unsqueeze(-1) * torch.einsum("btgi,btgj->btgij", v, v)
            m_ref = h_u @ m_mat @ h_v
            torch.testing.assert_close(m_fast, m_ref, atol=1e-5, rtol=1e-5)
            m_mat = m_fast
            assert torch.linalg.matrix_norm(m_mat, ord=2).max().item() <= 1.0 + 1e-5

        # freeze_c1 updates M on cycle 0 and keeps M bit-exact unchanged on cycles >= 1
        lanes = torch.randn(1, 3, 4, 64)
        h_sync = torch.randn(1, 3, 64)
        m0 = fo.init_operators(h_sync)
        p0 = model._pool_lanes(lanes)
        l1, m1, b1 = fo.step(lanes, p0, m0, h_sync, cycle_idx=0, op_mode="freeze_c1", rmsnorm_backend="torch", swiglu_backend="torch")
        assert b1.mean().item() > 0.0 and not torch.equal(m1, m0)
        _, m2, b2 = fo.step(l1, model._pool_lanes(l1), m1, h_sync, cycle_idx=1, op_mode="freeze_c1", rmsnorm_backend="torch", swiglu_backend="torch")
        assert b2.abs().max().item() == 0.0
        torch.testing.assert_close(m2, m1, rtol=0.0, atol=0.0)


def test_bf16_autocast_forward_backward_and_single_token_cache_bypass(monkeypatch):
    torch.manual_seed(5)
    model = Cuttlefish31Transformer(tiny()).train()
    for seq_t in (32, 1):
        model.zero_grad(set_to_none=True)
        x = torch.randint(2, 64, (1, seq_t))
        y = torch.randint(2, 64, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, loss, _ = model(x, targets=y, cycles=4, intra_doc_mask=False)
        assert logits is not None and loss is not None
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Nonfinite BF16 grad on {name} (T={seq_t})"

    # Single-token decode & cycles=0 must NOT invoke grouped_weight_cache
    called: list[int] = []
    orig_cache = model.base.burrow_core.moe.grouped_weight_cache

    def spy_cache(*args, **kwargs):
        called.append(1)
        return orig_cache(*args, **kwargs)

    monkeypatch.setattr(model.base.burrow_core.moe, "grouped_weight_cache", spy_cache)
    with model._moe_weight_cache(torch.device("cuda"), n_tokens=1, cycles=9):
        pass
    with model._moe_weight_cache(torch.device("cuda"), n_tokens=32, cycles=0):
        pass
    assert called == []


def test_diagnostics_respect_active_mask():
    torch.manual_seed(23)
    model = Cuttlefish31Transformer(tiny()).eval()
    x1 = torch.randint(2, 64, (2, 16))
    x2 = x1.clone()
    x2[:, 9:] = torch.randint(2, 64, (2, 7))
    mask = torch.zeros(2, 16, dtype=torch.bool)
    mask[:, :9] = True

    with torch.no_grad():
        l1, _, d1 = model(x1, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
        l2, _, d2 = model(x2, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
        torch.testing.assert_close(l1[:, :9], l2[:, :9], atol=1e-5, rtol=1e-5)
        assert d1 is not None and d2 is not None
        assert d1["op_spec_norm_max"] <= 1.0 + 1e-5
        assert d1["op_offdiag_energy_frac"] > 0.0
        for key, val1 in d1.items():
            if isinstance(val1, float):
                assert val1 == pytest.approx(d2[key], rel=1e-5, abs=1e-6), f"{key} changed under masked suffix"
            else:
                assert val1 == d2[key]


def test_param_groups_single_coverage_muon_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Cuttlefish31Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    fo = model.fast_op
    muon_ids = {
        id(fo.w_sub_in.weight),
        id(fo.w_sub_out.weight),
        id(fo.w_gate.weight),
        id(fo.w_up.weight),
        id(fo.w_down.weight),
    }
    adam_decay_ids = {id(fo.w_comp_down.weight), id(fo.w_comp_up.weight), id(fo.w_lane_write.weight)}
    nodecay_ids = {id(fo.op_in_norm.weight), id(fo.w_comp_up.bias), id(fo.w_lane_write.bias)}
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in muon_ids:
                assert g["use_muon"] and math.isclose(g["lr_mult"], 0.7)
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
            if step_idx == 1 or name.startswith("fast_op."):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        # Verify BOTH (u,v) rows and beta rows of w_comp_up received non-zero gradients on step 0!
        if step_idx == 0:
            per_g = fo.op_rank * (2 * fo.op_dim + 1)
            vec_d = 2 * fo.op_rank * fo.op_dim
            g_w = fo.w_comp_up.weight.grad.view(fo.n_op_groups, per_g, fo.op_comp_hidden)
            assert g_w[:, :vec_d, :].abs().sum().item() > 0.0
            assert g_w[:, vec_d:, :].abs().sum().item() > 0.0
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_asymmetric_prefill_cached_decode_and_doc_isolation():
    torch.manual_seed(7)
    model = Cuttlefish31Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 14))

    for cyc in (0, 2, 4, 8):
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


def test_checkpointing_gradient_load_parity_and_kill_switches():
    torch.manual_seed(11)
    ref = Cuttlefish31Transformer(tiny(grad_checkpoint_burrow=False, checkpoint_gear_b=False)).train()
    gb_ckp = Cuttlefish31Transformer(tiny(grad_checkpoint_burrow=False, checkpoint_gear_b=True)).train()
    full_ckp = Cuttlefish31Transformer(tiny(grad_checkpoint_burrow=True, checkpoint_gear_b=True)).train()
    gb_ckp.load_state_dict(ref.state_dict())
    full_ckp.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))
    for m in (ref, gb_ckp, full_ckp):
        m.reset_load_stats()
        logits, _, _ = m(x, cycles=4, track_load=True)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()

    for (_, p1), (_, p2), (_, p3) in zip(
        ref.named_parameters(), gb_ckp.named_parameters(), full_ckp.named_parameters(), strict=True
    ):
        assert p1.grad is not None and p2.grad is not None and p3.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(p1.grad, p3.grad, atol=1e-5, rtol=1e-4)

    expected_loads = 4 * 2 * 10 * 2
    assert ref.base.burrow_core.moe._load_total.item() == expected_loads
    assert gb_ckp.base.burrow_core.moe._load_total.item() == expected_loads
    assert full_ckp.base.burrow_core.moe._load_total.item() == expected_loads

    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=6, return_diagnostics=True)
        assert diag is not None and diag["op_spec_norm_max"] <= 1.0 + 1e-5

        for kw in (
            {"op_mode": "diagonal"},
            {"op_mode": "freeze_c1"},
            {"op_mode": "no_square"},
            {"collapse_lanes": True},
        ):
            alt, _, _ = ref(x, cycles=6, **kw)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)


@pytest.mark.parametrize("chunk_size", [1, 14])
@torch.no_grad()
def test_cached_document_isolation_across_eos_boundary(chunk_size):
    torch.manual_seed(7)
    model = Cuttlefish31Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (2, 24))
    ids[0, 9] = model.cfg.eos_id
    ids[1, 9:] = ids[0, 9:]

    full = model(ids, cycles=4, intra_doc_mask=True)[0][:, 10:]
    torch.testing.assert_close(full[0], full[1], rtol=1e-5, atol=1e-5)

    def decode(mask: bool) -> torch.Tensor:
        kv = model.make_cache(batch_size=2, max_seq_len=24, dtype=torch.float32, device="cpu")
        model(ids[:, :10], cycles=0, cache=kv, prefix_only=True, intra_doc_mask=mask)
        return torch.cat(
            [
                model(chunk, cache=kv, cycles=4, intra_doc_mask=mask)[0]
                for chunk in ids[:, 10:].split(chunk_size, dim=1)
            ],
            dim=1,
        )

    unmasked = decode(False)
    assert (unmasked[0] - unmasked[1]).abs().max().item() > 1e-3
    masked = decode(True)
    torch.testing.assert_close(masked[0], masked[1], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(masked, full, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_fp32_recurrent_operator_preserves_spectral_norm_under_bf16_autocast():
    torch.manual_seed(1729)
    model = Cuttlefish31Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (2, 12))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        # Verify step() keeps m_next in FP32 even under BF16 autocast
        lanes = torch.randn(1, 4, 4, 64, dtype=torch.bfloat16)
        h_sync = torch.randn(1, 4, 64, dtype=torch.bfloat16)
        m_ops = model.fast_op.init_operators(h_sync)
        assert m_ops.dtype == torch.float32
        _, m_next, _ = model.fast_op.step(
            lanes,
            model._pool_lanes(lanes),
            m_ops,
            h_sync,
            cycle_idx=0,
            op_mode="normal",
            rmsnorm_backend="torch",
            swiglu_backend="torch",
        )
        assert m_next.dtype == torch.float32

        for cycles in (1, 12, 30):
            _, _, diag = model(ids, cycles=cycles, intra_doc_mask=False, return_diagnostics=True)
            assert diag is not None
            assert diag["op_spec_norm_max"] <= 1.0 + 1e-5, (
                f"BF16 autocast spectral norm drift at C={cycles}: {diag['op_spec_norm_max']}"
            )


@torch.no_grad()
def test_diagonal_ablation_clears_offdiagonal_recurrent_memory():
    torch.manual_seed(13)
    model = Cuttlefish31Transformer(tiny()).eval()
    fo = model.fast_op
    eye = torch.eye(fo.op_dim).view(1, 1, 1, fo.op_dim, fo.op_dim)
    off_mask = eye == 0

    lanes = torch.randn(1, 4, 4, 64)
    h_sync = torch.randn(1, 4, 64)
    m_diag = fo.init_operators(h_sync)
    for cyc in range(4):
        lanes, m_diag, _ = fo.step(
            lanes,
            model._pool_lanes(lanes),
            m_diag,
            h_sync,
            cycle_idx=cyc,
            op_mode="diagonal",
            rmsnorm_backend="torch",
            swiglu_backend="torch",
        )
        assert m_diag.dtype == torch.float32
        assert m_diag[..., off_mask.squeeze()].abs().max().item() == 0.0
        assert torch.linalg.matrix_norm(m_diag, ord=2).max().item() <= 1.0 + 1e-5

    ids = torch.randint(2, 64, (2, 12))
    _, _, diag = model(ids, cycles=6, op_mode="diagonal", intra_doc_mask=False, return_diagnostics=True)
    assert diag is not None
    assert diag["op_offdiag_energy_frac"] == 0.0
    assert diag["op_spec_norm_max"] <= 1.0 + 1e-5


def test_sequential_matvec_matches_explicit_m_squared():
    torch.manual_seed(42)
    model = Cuttlefish31Transformer(tiny()).train()
    fo = model.fast_op
    lanes = torch.randn(1, 4, 4, 64, requires_grad=True)
    p_a = torch.randn(1, 4, 64, requires_grad=True)
    h_sync = torch.randn(1, 4, 64)
    m_ops = fo.init_operators(h_sync)

    # Actual sequential matvec implementation
    lanes_seq, m_next_seq, _ = fo.step(
        lanes, p_a, m_ops, h_sync, cycle_idx=0, op_mode="normal", rmsnorm_backend="torch", swiglu_backend="torch"
    )
    loss_seq = lanes_seq.float().square().mean() + m_next_seq.square().mean()
    grads_seq = torch.autograd.grad(loss_seq, (lanes, p_a, fo.w_sub_in.weight, fo.w_comp_up.weight))

    # Explicit M^2 reference calculation
    b, t, _ = p_a.shape
    g, m_dim, r = fo.n_op_groups, fo.op_dim, fo.op_rank
    per_group = r * (2 * m_dim + 1)
    vec_dim = 2 * r * m_dim
    p_norm = fo.op_in_norm(p_a, "torch")
    from models.trapdoor24.model import parameter_free_rms

    comp_in = torch.cat(
        (parameter_free_rms(p_a.float(), fo.eps), parameter_free_rms(p_a.float() - h_sync.float(), fo.eps)),
        dim=-1,
    )
    raw = fo.w_comp_up(F.silu(fo.w_comp_down(comp_in))).float().view(b, t, g, per_group)
    vecs = raw[..., :vec_dim].chunk(2 * r, dim=-1)
    betas = torch.sigmoid(raw[..., vec_dim:])
    m_ref = m_ops.float()
    for k_idx in range(r):
        u_k = F.normalize(vecs[2 * k_idx], dim=-1, eps=1e-6)
        v_k = F.normalize(vecs[2 * k_idx + 1], dim=-1, eps=1e-6)
        m_ref = fo.damped_householder_update(m_ref, u_k, v_k, betas[..., k_idx : k_idx + 1])
    z0 = fo.w_sub_in(p_norm).float().view(b, t, g, m_dim)
    m2 = torch.matmul(m_ref, m_ref)
    z_exec = torch.einsum("btgij,btgj->btgi", m2, z0).reshape(b, t, fo.op_subspace_dim)
    h_op = fo.w_sub_out(parameter_free_rms(z_exec, fo.eps))
    u_op = fo.w_down(F.silu(fo.w_gate(h_op)) * fo.w_up(p_norm))
    w_write = torch.tanh(F.linear(parameter_free_rms(h_op.float(), fo.eps), fo.w_lane_write.weight.float(), fo.w_lane_write.bias.float()))
    lanes_ref = lanes.float() + w_write.unsqueeze(-1) * u_op.float().unsqueeze(-2)
    loss_ref = lanes_ref.square().mean() + m_ref.square().mean()
    grads_ref = torch.autograd.grad(loss_ref, (lanes, p_a, fo.w_sub_in.weight, fo.w_comp_up.weight))

    torch.testing.assert_close(lanes_seq, lanes_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m_next_seq, m_ref, atol=1e-5, rtol=1e-5)
    for g_s, g_r in zip(grads_seq, grads_ref, strict=True):
        torch.testing.assert_close(g_s, g_r, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_batched_generation_eos_termination():
    torch.manual_seed(7)
    model = Cuttlefish31Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 14))
    first = int(model.generate_asymmetric(ids, 1).item())
    single = model.generate_asymmetric(ids, 4, eos_id=first)
    both = model.generate_asymmetric(ids.repeat(2, 1), 4, eos_id=first)
    assert single.shape == (1, 1)
    assert both.shape == (2, 1)
    torch.testing.assert_close(both, single.repeat(2, 1))

    # Staggered EOS: one row finishes immediately, another continues; finished row stays pinned at stop_id
    other = ids.clone()
    for seed in range(20):
        cand = torch.randint(2, 64, (1, 14), generator=torch.Generator().manual_seed(seed))
        if int(model.generate_asymmetric(cand, 1).item()) != first:
            other = cand
            break
    mixed = torch.cat((ids, other), dim=0)
    gen_mixed = model.generate_asymmetric(mixed, 4, eos_id=first)
    assert gen_mixed.shape[0] == 2 and gen_mixed.shape[1] >= 2
    assert (gen_mixed[0] == first).all()


@torch.no_grad()
def test_reference_cross_entropy_backend():
    torch.manual_seed(17)
    cfg = tiny()
    m_torch = Cuttlefish31Transformer(cfg, KernelConfig(cross_entropy="torch")).eval()
    m_ref = Cuttlefish31Transformer(cfg, KernelConfig(cross_entropy="ref")).eval()
    m_ref.load_state_dict(m_torch.state_dict())

    ids = torch.randint(2, 64, (2, 12))
    targets = torch.randint(2, 64, (2, 12))
    l_torch, loss_torch, _ = m_torch(ids, targets=targets, cycles=4, intra_doc_mask=False)
    l_ref, loss_ref, _ = m_ref(ids, targets=targets, cycles=4, intra_doc_mask=False)
    assert l_torch is not None and l_ref is not None
    assert loss_torch is not None and loss_ref is not None
    torch.testing.assert_close(l_ref, l_torch, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(loss_ref, loss_torch, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_fully_masked_diagnostics_independent_of_inactive_tokens():
    torch.manual_seed(7)
    model = Cuttlefish31Transformer(tiny()).eval()
    mask = torch.zeros((2, 14), dtype=torch.bool)
    a = torch.randint(2, 64, mask.shape)
    b = torch.randint(2, 64, mask.shape)
    stats_a = model.routing_diagnostics(a, mask)
    stats_b = model.routing_diagnostics(b, mask)
    assert stats_a == stats_b
    assert all(v == 0.0 for v in stats_a.values())

    _, _, full_a = model(a, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
    _, _, full_b = model(b, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
    assert full_a is not None and full_a == full_b
    for k, v in full_a.items():
        if isinstance(v, float):
            assert v == 0.0, f"Expected 0.0 for fully masked {k}, got {v}"
