"""Unit tests for Archerfish-33M (`archerfish33`) Latent SMC Particle Fork-and-Prune Tournament."""

from __future__ import annotations

import math

import pytest
import torch

from models import load_model_from_ckpt
from models.archerfish33 import (
    ARCHERFISH33_ARCH,
    ARCHERFISH33_EXACT_PARAMS,
    Archerfish33ModelConfig,
    Archerfish33Transformer,
)
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.kernels.registry import KernelConfig
from shared.model_api import (
    MANTIS_ARCHES,
    ZERO_PREFIX_MANTIS_ARCHES,
    asymmetric_gen_kwargs,
    causal_interventions,
    final_hidden,
    hidden_eval_kwargs,
)
from shared.muon import MuonAdamW


def tiny(**overrides) -> Archerfish33ModelConfig:
    kw = dict(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        r_sync=2,
        anchor_bottleneck=16,
        n_routed_experts=4,
        n_shared_experts=1,
        d_expert=16,
        top_k=2,
        n_particles=4,
        repel_rank=8,
        fit_hidden=16,
        fork_hidden=16,
        wta_max_tokens=16,
        q_chunk_tokens=4,
        default_eval_cycles=6,
        max_train_cycles=8,
        max_seq_len=48,
        grad_checkpoint_burrow=False,
    )
    kw.update(overrides)
    return Archerfish33ModelConfig(**kw)


def test_exact_parameter_count_kv_qr_offsets_and_muon_param_groups():
    cfg = Archerfish33ModelConfig()
    assert cfg.arch == ARCHERFISH33_ARCH
    assert cfg.expected_param_count() == ARCHERFISH33_EXACT_PARAMS
    assert cfg.depth_triple == (4, 6, 8)
    assert cfg.persistent_kv_bytes(1, 2048, 2) == 12 * 1024 * 1024

    model = Archerfish33Transformer(cfg)
    assert model.count_parameters() == ARCHERFISH33_EXACT_PARAMS
    assert ARCHERFISH33_ARCH in ZERO_PREFIX_MANTIS_ARCHES
    assert ARCHERFISH33_ARCH in MANTIS_ARCHES
    assert model.prefix_cycles == 0

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16)
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    # QR-orthogonal p_offsets with exact RMS = 0.25
    po = model.p_offsets.detach().float()
    row_rms = po.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(row_rms, torch.full_like(row_rms, 0.25), atol=1e-5, rtol=1e-5)
    gram = po @ po.T
    off = ~torch.eye(cfg.n_particles, dtype=torch.bool)
    assert gram[off].abs().max().item() < 1e-4

    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    grouped = [id(p) for g in groups for p in g["params"]]
    all_params = [id(p) for p in model.parameters()]
    assert len(grouped) == len(set(grouped)) == len(all_params)
    assert set(grouped) == set(all_params)

    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in (id(model.tok_emb.weight), id(model.p_offsets), id(model.fitness.w_fit2.bias)):
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in (
                id(model.w_seed_gain.weight),
                id(model.tournament.w_qk_repel.weight),
                id(model.fitness.w_q_fit.weight),
                id(model.fitness.w_fit1.weight),
                id(model.fitness.w_fit2.weight),
                id(model.tournament.w_fork1.weight),
                id(model.tournament.w_fork2.weight),
                id(model.particle_moe.router.weight),
            ):
                assert not g["use_muon"] and math.isclose(g["weight_decay"], 0.1)


def test_ste_top4_tournament_step0_gradients_and_wta_gating():
    torch.manual_seed(7)
    model = Archerfish33Transformer(tiny(wta_max_tokens=8)).train()
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    x = torch.randint(2, 64, (2, 12))  # 24 tokens > wta_max_tokens=8 -> exercises WTA gating!
    y = torch.randint(2, 64, (2, 12))
    roles = torch.full((2, 12), ROLE_PROMPT, dtype=torch.uint8)
    roles[:, 8:] = ROLE_ANSWER

    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        _, loss, _ = model(x, targets=y, cycles=6, aux_roles=roles, track_load=True)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
            if step_idx == 1 or "anchor.w_down" not in name:
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.particle_moe.load_balance_bias.mean().abs().item() < 1e-6


def test_asymmetric_r0_prefill_cached_decode_and_smc_kill_switches():
    torch.manual_seed(13)
    model = Archerfish33Transformer(tiny()).eval()
    seq = torch.randint(2, 64, (1, 16))

    with torch.no_grad():
        full_l, _, _ = model(seq, cycles=6, intra_doc_mask=False)
        assert full_l is not None

        kv = model.make_cache(batch_size=1, max_seq_len=32)
        model(seq[:, :10], cycles=0, cache=kv, prefix_only=True, intra_doc_mask=False)
        assert kv.seq_len == 10
        outs = []
        for pos in range(10, 16):
            sl, _, _ = model(seq[:, pos : pos + 1], cycles=6, cache=kv, intra_doc_mask=False)
            assert sl is not None
            outs.append(sl)
        assert kv.seq_len == 16
        torch.testing.assert_close(torch.cat(outs, dim=1), full_l[:, 10:], atol=1e-4, rtol=1e-4)

        # generate_asymmetric works cleanly for normal + both kill-switches
        gen = model.generate_asymmetric(seq[:, :10], max_new_tokens=5, cycles_answer=6)
        assert gen.shape == (1, 5)

        l_np, _, _ = model(seq, cycles=6, smc_mode="no_prune_uniform", intra_doc_mask=False)
        l_sp, _, diag_sp = model(
            seq, cycles=6, smc_mode="single_particle", return_diagnostics=True, intra_doc_mask=False
        )
        assert l_np is not None and l_sp is not None and diag_sp is not None
        assert not torch.allclose(full_l, l_np, atol=1e-5)
        assert not torch.allclose(full_l, l_sp, atol=1e-5)
        assert math.isclose(diag_sp["particle_mean_offdiag_cos"], 1.0, abs_tol=1e-4)

        # cycles=0 baseline runs cleanly
        l0, _, diag0 = model(seq, cycles=0, return_diagnostics=True, intra_doc_mask=False)
        assert l0 is not None and diag0 is not None and diag0["cycles"] == 0


def test_packed_doc_isolation_bf16_ckpt_and_active_mask_diagnostics():
    torch.manual_seed(29)
    model = Archerfish33Transformer(tiny(grad_checkpoint_burrow=True)).train()

    for seq_t in (12, 1):
        model.zero_grad(set_to_none=True)
        x = torch.randint(2, 64, (1, seq_t))
        y = torch.randint(2, 64, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            l, loss, _ = model(x, targets=y, cycles=4, intra_doc_mask=False)
        assert l is not None and loss is not None and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    model.eval()
    packed = torch.randint(2, 64, (2, 20))
    packed[:, 9] = 1
    packed[1, 10:] = packed[0, 10:]
    alt = packed.clone()
    alt[1, :9] = torch.randint(2, 64, (9,))
    with torch.no_grad():
        la, _, _ = model(packed, cycles=6, intra_doc_mask=True)
        lb, _, _ = model(alt, cycles=6, intra_doc_mask=True)
        assert la is not None and lb is not None
        torch.testing.assert_close(la[1, 10:], lb[1, 10:], atol=1e-5, rtol=1e-5)

        lu_a, _, _ = model(packed, cycles=6, intra_doc_mask=False)
        lu_b, _, _ = model(alt, cycles=6, intra_doc_mask=False)
        assert lu_a is not None and lu_b is not None
        assert not torch.allclose(lu_a[1, 10:], lu_b[1, 10:], atol=1e-5)

    x1 = torch.randint(2, 64, (1, 16))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(2, 64, (1, 6))
    mask = torch.ones((1, 16), dtype=torch.bool)
    mask[:, 10:] = False
    d1 = model.routing_diagnostics(x1, active_mask=mask)
    d2 = model.routing_diagnostics(x2, active_mask=mask)
    for k in d1:
        assert d1[k] == pytest.approx(d2[k], rel=1e-6, abs=1e-6)


def test_checkpoint_roundtrip_and_model_api(tmp_path):
    torch.manual_seed(43)
    cfg = tiny()
    model = Archerfish33Transformer(cfg).eval()
    ckpt_path = tmp_path / "af33.pt"
    torch.save(
        {
            "arch": ARCHERFISH33_ARCH,
            "model_config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    loaded, _ = load_model_from_ckpt(ckpt_path, torch.device("cpu"))
    assert isinstance(loaded, Archerfish33Transformer)
    x = torch.randint(2, 64, (1, 10))
    with torch.no_grad():
        h_a, _ = final_hidden(model, x, **hidden_eval_kwargs(model, cycles=6))
        h_b, _ = final_hidden(loaded, x, **hidden_eval_kwargs(loaded, cycles=6))
        torch.testing.assert_close(h_a, h_b)

    assert asymmetric_gen_kwargs(loaded, cycles=6, smc_mode="no_prune_uniform") == {
        "cycles_answer": 6,
        "smc_mode": "no_prune_uniform",
        "compare_options": None,
    }
    assert hidden_eval_kwargs(loaded, cycles=6, smc_mode="single_particle") == {
        "cycles": 6,
        "intra_doc_mask": False,
        "smc_mode": "single_particle",
    }
    c_c, intervs = causal_interventions(loaded)
    assert c_c == 6 and intervs == [
        ("no_prune_uniform", {"smc_mode": "no_prune_uniform"}),
        ("single_particle", {"smc_mode": "single_particle"}),
    ]


@pytest.mark.parametrize("chunk_size", [1, 10])
@torch.no_grad()
def test_cached_document_isolation_across_eos_boundary(chunk_size):
    torch.manual_seed(7)
    model = Archerfish33Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (2, 20))
    ids[0, 9] = model.cfg.eos_id
    ids[1, 9:] = ids[0, 9:]

    full = model(ids, cycles=6, intra_doc_mask=True)[0][:, 10:]
    torch.testing.assert_close(full[0], full[1], rtol=1e-4, atol=1e-4)

    def decode(mask: bool) -> torch.Tensor:
        kv = model.make_cache(batch_size=2, max_seq_len=20, dtype=torch.float32, device=ids.device)
        model(ids[:, :10], cycles=0, cache=kv, prefix_only=True, intra_doc_mask=mask)
        return torch.cat(
            [
                model(chunk, cache=kv, cycles=6, intra_doc_mask=mask)[0]
                for chunk in ids[:, 10:].split(chunk_size, dim=1)
            ],
            dim=1,
        )

    unmasked = decode(False)
    assert (unmasked[0] - unmasked[1]).abs().max().item() > 1e-3
    masked = decode(True)
    torch.testing.assert_close(masked[0], masked[1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(masked, full, rtol=1e-4, atol=1e-4)


def test_wta_retains_single_vocab_buffer_and_matches_naive_min():
    torch.manual_seed(17)
    cfg = tiny(wta_max_tokens=12, n_particles=4)
    model = Archerfish33Transformer(cfg).train()
    b, t, p, d = 1, 12, cfg.n_particles, cfg.d_model
    v = cfg.vocab_size

    h_particles = torch.randn(b, t, p, d, requires_grad=True)
    h_sync = torch.randn(b, t, d, requires_grad=True)
    targets = torch.randint(0, v, (b, t))
    valid_mask = torch.ones((b, t), dtype=torch.bool)

    saved_vocab_ptrs: set[int] = set()

    def pack_hook(tensor: torch.Tensor):
        if tensor.ndim == 2 and tensor.shape == (b * t, v):
            saved_vocab_ptrs.add(tensor.untyped_storage().data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda x: x):
        loss_opt = model._compute_wta_diversity_loss(
            h_particles,
            h_sync,
            targets,
            valid_mask=valid_mask,
            aux_roles=None,
            normalize=None,
            alpha=None,
            rmsnorm_b="torch",
            swiglu_b="torch",
        )
    assert loss_opt is not None
    # Winner-only backward retains 1 unique vocab-sized log-softmax buffer, not P=4!
    assert len(saved_vocab_ptrs) == 1
    grads_opt = torch.autograd.grad(
        loss_opt, (h_particles, h_sync, model.tok_emb.weight, model.coda_w_down.weight)
    )

    # Naive P-pass reference (retains P distinct vocab-sized buffers)
    naive_vocab_ptrs: set[int] = set()

    def naive_pack_hook(tensor: torch.Tensor):
        if tensor.ndim == 2 and tensor.shape == (b * t, v):
            naive_vocab_ptrs.add(tensor.untyped_storage().data_ptr())
        return tensor

    ce_list = []
    h_sub = h_particles.reshape(b * t, p, d)
    hs_sub = h_sync.reshape(b * t, d)
    y_sub = targets.reshape(-1)
    with torch.autograd.graph.saved_tensors_hooks(naive_pack_hook, lambda x: x):
        for pi in range(p):
            hp_norm = model.tournament.exit_norm(h_sub[:, pi, :], "torch")
            h_out_p = model._coda_exit(hp_norm, hs_sub, normalize=None, alpha=None, rmsnorm_b="torch", swiglu_b="torch")
            logits_p = torch.nn.functional.linear(h_out_p, model.tok_emb.weight)
            ce_list.append(torch.nn.functional.cross_entropy(logits_p.float(), y_sub, reduction="none"))
        loss_ref = float(cfg.wta_loss_coeff) * torch.stack(ce_list, dim=-1).min(dim=-1).values.mean()
    assert len(naive_vocab_ptrs) == p
    grads_ref = torch.autograd.grad(
        loss_ref, (h_particles, h_sync, model.tok_emb.weight, model.coda_w_down.weight)
    )

    torch.testing.assert_close(loss_opt, loss_ref, atol=1e-6, rtol=1e-6)
    for g_o, g_r in zip(grads_opt, grads_ref, strict=True):
        torch.testing.assert_close(g_o, g_r, atol=1e-5, rtol=1e-5)


def test_moe_weight_cache_skips_when_custom_decode_eligible(monkeypatch):
    cfg = tiny(n_particles=4)
    m_custom = Archerfish33Transformer(cfg, KernelConfig(overrides={"trapdoor_moe_decode": "custom"}))
    m_torch = Archerfish33Transformer(cfg, KernelConfig())

    calls: list[str] = []

    def make_spy(tag: str):
        def _spy(*args, **kwargs):
            from contextlib import nullcontext

            calls.append(tag)
            return nullcontext()

        return _spy

    monkeypatch.setattr(m_custom.particle_moe, "grouped_weight_cache", make_spy("custom"))
    monkeypatch.setattr(m_torch.particle_moe, "grouped_weight_cache", make_spy("torch"))
    if not hasattr(torch.nn.functional, "grouped_mm"):
        monkeypatch.setattr(torch.nn.functional, "grouped_mm", object(), raising=False)

    # Custom decode eligible (n_tokens <= 8): must NOT prepare grouped expert weights
    with m_custom._moe_weight_cache(torch.device("cuda"), n_tokens=8, cycles=6):
        pass
    assert calls == []

    # Larger batch/prefill (n_tokens > 8): custom decode not used, grouped cache SHOULD activate
    with m_custom._moe_weight_cache(torch.device("cuda"), n_tokens=16, cycles=6):
        pass
    assert calls == ["custom"]

    # Torch backend (no custom decoder): n_tokens=8 may use grouped cache; cycles=0 or n_tokens=1 never does
    calls.clear()
    with m_torch._moe_weight_cache(torch.device("cuda"), n_tokens=8, cycles=6):
        pass
    with m_torch._moe_weight_cache(torch.device("cuda"), n_tokens=1, cycles=6):
        pass
    with m_torch._moe_weight_cache(torch.device("cuda"), n_tokens=16, cycles=0):
        pass
    assert calls == ["torch"]


def test_training_flops_includes_wta_and_scales_with_coverage():
    cfg_wta = Archerfish33ModelConfig(wta_loss_coeff=0.05, wta_max_tokens=2048)
    cfg_no_wta = Archerfish33ModelConfig(wta_loss_coeff=0.0, wta_max_tokens=2048)
    cfg_half_wta = Archerfish33ModelConfig(wta_loss_coeff=0.05, wta_max_tokens=1024)

    d = cfg_wta.d_model
    coda = d + 3 * d * cfg_wta.d_ff_coda + d
    lm_head = cfg_wta.vocab_size * d
    expected_wta = float(2 * cfg_wta.n_particles + 6) * float(d + coda + lm_head)

    f_wta = cfg_wta.training_flops_per_token(2048, 6)
    f_no_wta = cfg_no_wta.training_flops_per_token(2048, 6)
    f_half = cfg_half_wta.training_flops_per_token(2048, 6)

    assert f_wta - f_no_wta == pytest.approx(expected_wta, rel=1e-9)
    assert f_half - f_no_wta == pytest.approx(0.5 * expected_wta, rel=1e-9)
    assert cfg_wta.training_flops_per_token(2048, 0) == pytest.approx(cfg_no_wta.training_flops_per_token(2048, 0))


@torch.no_grad()
def test_batched_generation_eos_termination_and_default_eos():
    torch.manual_seed(7)
    model = Archerfish33Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 12))
    first = int(model.generate_asymmetric(ids, 1).item())

    # Identical prompts terminate immediately when batched, matching single-row generation
    single = model.generate_asymmetric(ids, 5, eos_id=first)
    both = model.generate_asymmetric(ids.repeat(2, 1), 5, eos_id=first)
    assert single.shape == (1, 1)
    assert both.shape == (2, 1)
    torch.testing.assert_close(both, single.repeat(2, 1))

    # Default eos_id=None uses cfg.eos_id
    prev_eos = model.cfg.eos_id
    model.cfg.eos_id = first
    try:
        default_eos_both = model.generate_asymmetric(ids.repeat(2, 1), 5)
    finally:
        model.cfg.eos_id = prev_eos
    assert default_eos_both.shape == (2, 1)
    torch.testing.assert_close(default_eos_both, single.repeat(2, 1))

    # Staggered EOS: finished row stays pinned at stop_id while other row continues
    other = ids.clone()
    for seed in range(25):
        cand = torch.randint(2, 64, (1, 12), generator=torch.Generator().manual_seed(seed))
        if int(model.generate_asymmetric(cand, 1).item()) != first:
            other = cand
            break
    mixed = torch.cat((ids, other), dim=0)
    gen_mixed = model.generate_asymmetric(mixed, 5, eos_id=first)
    assert gen_mixed.shape[0] == 2 and gen_mixed.shape[1] >= 2
    assert (gen_mixed[0] == first).all()


@torch.no_grad()
def test_particle_collapse_diagnostics_ancestry_and_empty_mask():
    torch.manual_seed(19)
    cfg = tiny(n_particles=4)
    model = Archerfish33Transformer(cfg).eval()
    x = torch.randint(2, 64, (2, 12))
    y = torch.randint(2, 64, (2, 12))
    mask = torch.ones((2, 12), dtype=torch.bool)
    mask[:, :4] = False

    # Normal R=6 (2 tournaments) exposes ancestry survival, disagreement, oracle/pooled acc & WTA win stats
    _, _, diag = model(x, targets=y, cycles=6, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
    assert diag is not None
    assert 1.0 <= diag["particle_surviving_ancestors"] <= cfg.n_particles / 2
    assert 0.0 < diag["particle_ancestor_survival_frac"] <= 0.5
    assert len(diag["particle_surviving_ancestors_per_tournament"]) == 2
    assert 0.0 <= diag["particle_pred_disagreement"] <= 1.0
    assert 1.0 <= diag["particle_unique_preds"] <= cfg.n_particles
    assert 0.0 <= diag["particle_oracle_acc"] <= 1.0
    assert 0.0 <= diag["particle_pooled_acc"] <= 1.0
    assert diag["particle_oracle_gain"] == pytest.approx(diag["particle_oracle_acc"] - diag["particle_pooled_acc"])
    assert 0.0 <= diag["particle_wta_win_entropy_norm"] <= 1.0 + 1e-6
    assert 1.0 / cfg.n_particles - 1e-6 <= diag["particle_wta_max_win_frac"] <= 1.0
    assert sum(diag["particle_wta_win_fracs"]) == pytest.approx(1.0, abs=1e-5)

    rstats = model.routing_diagnostics(x, active_mask=mask, targets=y)
    for k in (
        "particle_surviving_ancestors",
        "particle_ancestor_survival_frac",
        "particle_pred_disagreement",
        "particle_unique_preds",
        "particle_oracle_acc",
        "particle_pooled_acc",
        "particle_oracle_gain",
        "particle_wta_win_entropy_norm",
        "particle_wta_max_win_frac",
    ):
        assert k in rstats and isinstance(rstats[k], float)

    # single_particle mode: zero disagreement, unique_preds=1.0, all P ancestors preserved
    _, _, diag_sp = model(
        x, cycles=6, smc_mode="single_particle", active_mask=mask, return_diagnostics=True, intra_doc_mask=False
    )
    assert diag_sp is not None
    assert diag_sp["particle_pred_disagreement"] == 0.0
    assert diag_sp["particle_unique_preds"] == 1.0
    assert diag_sp["particle_surviving_ancestors"] == float(cfg.n_particles)

    # Fully masked active_mask returns all-zero diagnostics independent of inactive tokens
    empty_mask = torch.zeros((2, 12), dtype=torch.bool)
    a = torch.randint(2, 64, (2, 12))
    b = torch.randint(2, 64, (2, 12))
    _, _, da = model(a, targets=y, cycles=6, active_mask=empty_mask, return_diagnostics=True, intra_doc_mask=False)
    _, _, db = model(b, targets=y, cycles=6, active_mask=empty_mask, return_diagnostics=True, intra_doc_mask=False)
    assert da is not None and da == db
    for k, v in da.items():
        if isinstance(v, float):
            assert v == 0.0, f"Expected 0.0 for empty-mask {k}, got {v}"
