"""Comprehensive tests for production Mantis-Turbo (`models/mantis_turbo/`).

Verifies exact parity with `scripts/check_mantis_turbo.py`, parameter/FLOP/KV accounting,
ordered/shuffled/paired depth schedules, Gear B controller & interventions, gradient checkpointing,
asymmetric cached decoding, Mac Metal/NEON custom kernels, checkpoint round-trip, and shared API.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from models import load_model_from_ckpt
from models.mantis_turbo import (
    MANTIS_TURBO_EXACT_PARAMS,
    MantisTurboModelConfig,
    MantisTurboTrainConfig,
    MantisTurboTransformer,
)
from models.mantis_turbo.model import CompareLanes, exit_boundary, lane_inputs
from models.trapdoor24.model import parameter_free_rms as rms
from scripts.check_mantis_turbo import MantisTurbo as RefMantisTurbo
from scripts.check_mantis_turbo import pilot_depths as ref_pilot_depths
from shared.kernels.registry import KernelConfig
from shared.model_api import evaluation_kwargs, final_hidden
from shared.optim import save_checkpoint

_HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
_CUSTOM_OVERRIDES = {
    "trapdoor_sinkhorn": "custom",
    "trapdoor_mhc_scatter_combine": "custom",
    "trapdoor_mhc_mix_writeback": "custom",
    "trapdoor_moe_decode": "custom",
    "mantis_compare_prep": "custom",
    "mantis_compare_writeback": "custom",
    "mantis_compare_decode": "custom",
}


def test_param_count_kv_and_flops_exact():
    cfg = MantisTurboModelConfig()
    model = MantisTurboTransformer(cfg)
    assert model.count_parameters() == cfg.expected_param_count() == MANTIS_TURBO_EXACT_PARAMS == 25_652_976
    assert cfg.compare_param_count() == 819_272
    assert cfg.compare_flops_per_token() == 5_534_352.0

    # Exact T=2048 MFLOPs/token from docs/model_concepts/mantis_turbo_concept.md
    assert pytest.approx(cfg.training_flops_per_token(2048, 6) / 1e6, abs=1e-3) == 278.565
    assert pytest.approx(cfg.training_flops_per_token(2048, 9) / 1e6, abs=1e-3) == 346.250
    assert pytest.approx(cfg.training_flops_per_token(2048, 12) / 1e6, abs=1e-3) == 413.934

    cache = model.make_cache(batch_size=1, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024**2

    with pytest.raises(ValueError, match="four lanes|4 lanes"):
        MantisTurboModelConfig(k_lanes=6)


def test_depth_schedule_matches_reference_and_resumes():
    ref_ord, ref_shuf = ref_pilot_depths(seed=1729)

    tcfg_ord = MantisTurboTrainConfig.for_stage("mantis_turbo", pilot_scale=0.1)
    tcfg_ord.schedule_mode = "ordered"
    tcfg_ord.schedule_seed = 1729
    sched_ord = tcfg_ord.build_depth_schedule()
    assert sched_ord.depths == ref_ord
    assert len(sched_ord) == 1984
    assert sched_ord.deep_pre_cooldown_updates == 229
    assert sched_ord.cooldown_counts == {6: 92, 9: 121, 12: 92}

    tcfg_shuf = MantisTurboTrainConfig.for_stage("mantis_turbo", pilot_scale=0.1)
    tcfg_shuf.schedule_mode = "shuffled"
    tcfg_shuf.schedule_seed = 1729
    sched_shuf = tcfg_shuf.build_depth_schedule()
    assert sched_shuf.depths == ref_shuf
    # Pre-cooldown blocks have equal tokens (2 half-batch updates before ramp, 1 full-batch after)
    ramp_updates = 2 * (tcfg_ord.batch_ramp_tokens // tcfg_ord.batch_tokens)

    def _tokens_by_depth(depths: list[int]) -> dict[int, int]:
        out: dict[int, int] = {}
        for i, d in enumerate(depths):
            tok = tcfg_ord.initial_batch_tokens if i < ramp_updates else tcfg_ord.batch_tokens
            out[d] = out.get(d, 0) + tok
        return out

    assert _tokens_by_depth(sched_ord.depths) == _tokens_by_depth(sched_shuf.depths)
    assert sched_ord.depths[sched_ord.cooldown_step :] == sched_shuf.depths[sched_shuf.cooldown_step :]

    # Paired Trapdoor schedule maps 6->8, 9->12, 12->16
    tcfg_td = MantisTurboTrainConfig.for_stage("trapdoor24_paired", pilot_scale=0.1)
    tcfg_td.schedule_mode = "ordered"
    tcfg_td.schedule_seed = 1729
    sched_td = tcfg_td.build_depth_schedule()
    assert sched_td.cooldown_counts == {8: 92, 12: 121, 16: 92}
    assert all(b == {6: 8, 9: 12, 12: 16}[a] for a, b in zip(sched_ord.depths, sched_td.depths, strict=True))

    # Deterministic cursor save/restore
    first_10 = [sched_ord.next_depth() for _ in range(10)]
    st = sched_ord.state_dict()
    sched_re = tcfg_ord.build_depth_schedule()
    sched_re.load_state_dict(st)
    assert sched_re.cursor == 10
    assert first_10 == ref_ord[:10]
    assert [sched_re.next_depth() for _ in range(5)] == ref_ord[10:15]


def test_exact_parity_with_reference_script():
    torch.manual_seed(1729)
    ref = RefMantisTurbo().eval()
    prod = MantisTurboTransformer(MantisTurboModelConfig()).eval()
    prod.load_state_dict(ref.state_dict(), strict=True)

    ids = torch.randint(2, 8192, (2, 12))
    with torch.no_grad():
        for cycles in (0, 3, 6):
            for gear in ("compare", "skip", "skip_last", "uniform", "flip_diff", "zero_diff"):
                y_ref = ref(ids, cycles, gear=gear)
                y_prod, _, _ = prod(ids, cycles=cycles, gear=gear, use_flex_mask=False)
                torch.testing.assert_close(y_prod, y_ref, atol=1e-5, rtol=1e-5)

        # Donor recovery (skip B, normalize=False, alpha=0.0) == exact Trapdoor24Transformer
        y_donor_td, _, _ = prod.base(ids, r_burrow=3, use_flex_mask=False)
        y_donor_mt, _, _ = prod(ids, cycles=3, gear="skip", normalize=False, alpha=0.0, use_flex_mask=False)
        torch.testing.assert_close(y_donor_mt, y_donor_td, atol=1e-6, rtol=1e-6)


def test_compare_lanes_controller_stress_and_stats():
    torch.manual_seed(77)
    cfg = MantisTurboModelConfig()
    b = CompareLanes(cfg).eval()

    unit = rms(torch.randn(3, 4, 512)).requires_grad_()
    r = torch.randn(3, 4, requires_grad=True)
    s = torch.randn(3, 4, 4, requires_grad=True)
    a = r.softmax(-1)
    p = s.masked_fill(b.diagonal, -torch.inf).softmax(-1)
    ctx, diff, _, _ = lane_inputs(unit, a, p)
    centered = unit - unit.mean(-2, keepdim=True)
    explicit = (a.unsqueeze(-1) * (centered - p @ centered)).sum(-2)
    scale = 0.01 * unit.square().mean((-2, -1))[:, None] + 1e-6
    ref = explicit / (explicit.square().mean(-1, keepdim=True) + scale).sqrt()
    torch.testing.assert_close(diff, ref, atol=2e-6, rtol=2e-5)

    # BF16 storage stress with FP32 controller
    near = torch.randn(2, 1, 512) * 0.09 + torch.randn(2, 4, 512) * 1e-4
    spread = torch.tensor([7.0, 14.0, 28.0, 47.6])[:, None] * unit.detach()
    for sample in (near, spread):
        x = sample.bfloat16().requires_grad_()
        out, stats = b(x, return_stats=True)
        grad = torch.autograd.grad(out.float().square().mean(), x)[0]
        assert out.dtype == x.dtype and out.isfinite().all() and grad.isfinite().all()
        assert stats is not None and "compare_diff_raw_rms" in stats and "compare_below_floor_frac" in stats

    # Exit boundary invariance to positive scaling of h_sync
    with torch.no_grad():
        sync = torch.randn_like(ctx)
        torch.testing.assert_close(
            exit_boundary(ctx, sync, normalize=True, alpha=0.1),
            exit_boundary(ctx, sync * 100.0, normalize=True, alpha=0.1),
        )


def test_asymmetric_cache_packed_causality_and_grad_checkpointing():
    torch.manual_seed(42)
    cfg = MantisTurboModelConfig()
    model = MantisTurboTransformer(cfg).eval()
    ids = torch.randint(2, cfg.vocab_size, (1, 10))

    with torch.no_grad():
        # Cached asymmetric prefix_only=True + step decode matches full forward at 6, 9, 12 cycles
        for cycles in (6, 9, 12):
            full, _, _ = model(ids, cycles=cycles, use_flex_mask=False)
            cache = model.make_cache(batch_size=1, max_seq_len=16, dtype=torch.float32, device="cpu")
            pref, _, _ = model(ids[:, :6], cycles=0, cache=cache, prefix_only=True, use_flex_mask=False)
            assert pref is None
            for i in range(6, 10):
                step_out, _, _ = model(ids[:, i : i + 1], cycles=cycles, cache=cache, use_flex_mask=False)
                torch.testing.assert_close(step_out, full[:, i : i + 1], atol=2e-5, rtol=2e-5)
            assert cache.seq_len == 10

        # Packed intra-document causality
        packed = ids.clone()
        packed[:, 4] = cfg.eos_id
        changed = packed.clone()
        changed[:, 0] = 2 + (changed[:, 0] - 1) % (cfg.vocab_size - 2)
        changed[:, -1] = 2 + (changed[:, -1] - 1) % (cfg.vocab_size - 2)
        y1, _, _ = model(packed, cycles=3, use_flex_mask=False)
        y2, _, _ = model(changed, cycles=3, use_flex_mask=False)
        torch.testing.assert_close(y1[:, 5:8], y2[:, 5:8])

        # Asymmetric generation smoke test
        gen = model.generate_asymmetric(ids[:, :5], max_new_tokens=4, cycles_answer=6)
        assert gen.shape[0] == 1 and 1 <= gen.shape[1] <= 4

    # Gradient checkpointing parity (Compare only AND full Burrow A+B) + load balance single-counting
    x = torch.randint(2, cfg.vocab_size, (1, 8))
    y = torch.randint(2, cfg.vocab_size, (1, 8))
    ref_m = MantisTurboTransformer(MantisTurboModelConfig()).train()
    ref_m.reset_load_stats()
    logits_r, _, _ = ref_m(x, cycles=2, track_load=True, use_flex_mask=False)
    F.cross_entropy(logits_r.flatten(0, 1), y.flatten()).backward()
    ref_load_total = float(ref_m.base.burrow_core.moe._load_total.item())

    for ckpt_b, ckpt_ab in ((True, False), (False, True)):
        cm = MantisTurboTransformer(
            MantisTurboModelConfig(grad_checkpoint_compare=ckpt_b, grad_checkpoint_burrow=ckpt_ab)
        ).train()
        cm.load_state_dict(ref_m.state_dict(), strict=True)
        cm.reset_load_stats()
        logits_c, _, _ = cm(x, cycles=2, track_load=True, use_flex_mask=False)
        F.cross_entropy(logits_c.flatten(0, 1), y.flatten()).backward()
        assert float(cm.base.burrow_core.moe._load_total.item()) == ref_load_total
        torch.testing.assert_close(logits_c, logits_r, atol=1e-5, rtol=1e-5)
        for (_, pr), (_, pc) in zip(ref_m.named_parameters(), cm.named_parameters(), strict=True):
            assert pc.grad is not None and pr.grad is not None
            torch.testing.assert_close(pc.grad, pr.grad, atol=1e-4, rtol=1e-4)


def test_param_groups_checkpoint_roundtrip_and_shared_api(tmp_path: Path):
    torch.manual_seed(99)
    cfg = MantisTurboModelConfig()
    model = MantisTurboTransformer(cfg).eval()

    # Exact optimizer group coverage
    for use_muon in (False, True):
        groups = model.param_groups(0.1, use_muon=use_muon, muon_weight_decay=0.05, core_lr_mult=0.7)
        owners = {id(p): g for g in groups for p in g["params"]}
        assert len(owners) == sum(len(g["params"]) for g in groups)
        assert set(owners) == {id(p) for p in model.parameters() if p.requires_grad}

    # Shared model_api contract
    kw = evaluation_kwargs(model)
    assert kw == {"cycles": 6, "intra_doc_mask": False}
    ids = torch.randint(2, cfg.vocab_size, (1, 6))
    with torch.no_grad():
        h, diag = final_hidden(model, ids, return_diagnostics=True, use_flex_mask=False, **kw)
    assert h.shape == (1, 6, cfg.d_model)
    assert diag is not None and "compare_diff_raw_rms" in diag and "h_sync_rms" in diag

    # Checkpoint save & load_model_from_ckpt round-trip (with custom kernels!)
    tcfg = MantisTurboTrainConfig.for_stage("mantis_turbo", pilot_scale=0.1)
    opt = torch.optim.AdamW(model.param_groups(0.1), lr=1e-4)
    ckpt_path = tmp_path / "mantis_ckpt.pt"
    save_checkpoint(ckpt_path, model, opt, tcfg, step=5, tokens_seen=1024, cumulative_flops=1e9, arch="mantis_turbo")

    loaded, payload = load_model_from_ckpt(ckpt_path, device="cpu", kernel_backend="custom")
    assert isinstance(loaded, MantisTurboTransformer)
    assert payload["arch"] == "mantis_turbo"
    with torch.no_grad():
        y1, _, _ = model(ids[:, :1], cycles=6, use_flex_mask=False)
        y2, _, _ = loaded(ids[:, :1], cycles=6, use_flex_mask=False)
    torch.testing.assert_close(y1, y2, atol=3e-4, rtol=3e-4)


@pytest.mark.skipif(not _HAS_MPS, reason="Apple Silicon MPS device unavailable")
def test_mantis_turbo_mps_custom_kernel_parity():
    device = torch.device("mps")
    torch.manual_seed(123)
    cfg = MantisTurboModelConfig()
    m_torch = MantisTurboTransformer(cfg, KernelConfig(default="torch")).to(device).eval()
    m_custom = MantisTurboTransformer(cfg, KernelConfig(default="torch", overrides=_CUSTOM_OVERRIDES)).to(device).eval()
    m_custom.load_state_dict(m_torch.state_dict())

    prompt = torch.randint(2, cfg.vocab_size, (1, 16), device=device)
    c1 = m_torch.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device=device)
    c2 = m_custom.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device=device)
    with torch.no_grad():
        m_torch(prompt[:, :-1], cycles=0, cache=c1, prefix_only=True)
        m_custom(prompt[:, :-1], cycles=0, cache=c2, prefix_only=True)
        y1, _, _ = m_torch(prompt[:, -1:], cycles=6, cache=c1)
        y2, _, _ = m_custom(prompt[:, -1:], cycles=6, cache=c2)
    torch.testing.assert_close(y1, y2, atol=4e-4, rtol=4e-4)


def test_v2_1b_mix_and_packing_helpers():
    from models.mantis_turbo.config import MANTIS_V2_1B_COOLDOWN_WEIGHTS, MANTIS_V2_1B_DOMAIN_WEIGHTS
    from models.mantis_turbo.train import _build_role_weights
    from scripts.prepare_mantis_1b_data import _format_openfrontier_row, _lua_passes_quality

    assert pytest.approx(sum(MANTIS_V2_1B_DOMAIN_WEIGHTS.values()), abs=1e-9) == 1.0
    assert pytest.approx(sum(MANTIS_V2_1B_COOLDOWN_WEIGHTS.values()), abs=1e-9) == 1.0
    assert set(MANTIS_V2_1B_DOMAIN_WEIGHTS) == set(MANTIS_V2_1B_COOLDOWN_WEIGHTS)
    assert MANTIS_V2_1B_DOMAIN_WEIGHTS["openfrontier"] == 0.0
    assert MANTIS_V2_1B_COOLDOWN_WEIGHTS["openfrontier"] > 0.0

    tcfg = MantisTurboTrainConfig.for_stage("mantis_turbo", pilot_scale=1.0)
    tcfg.apply_data_mix("v2_1b")
    rw = _build_role_weights(tcfg)
    assert rw["loop_fuel"].w_answer == tcfg.reasoning_w_answer
    assert rw["openfrontier"].w_answer == tcfg.trace_w_answer
    assert rw["finemath"].w_answer == 1.0

    good_lua = "local function fib(n)\n  if n < 2 then return n end\n  return fib(n-1) + fib(n-2)\nend\n" * 4
    assert _lua_passes_quality(good_lua) is None
    assert _lua_passes_quality("x=1") == "too_short"
    assert _lua_passes_quality(("a" * 250) + "\n" * 5) == "long_line"
    assert _lua_passes_quality(("!@#$%^&*()\n" * 30)) == "low_alnum"

    row = _format_openfrontier_row(
        {"prompt": "2+2?", "reasoning": "Add 2 and 2.", "solution": "4", "verified": True}
    )
    assert row == {"prompt": "User\n2+2?\nAssistant\n", "answer": "Add 2 and 2.\n\n4"}
    assert _format_openfrontier_row({"prompt": "x", "solution": "y", "verified": False}) is None

    # Cumulative sampling preserves small domains (e.g. lua_oss=1.5% / 1.0%) across batch sizes & cooldown
    from shared.data import cumulative_counts

    paired = {"prontoqa", "lua_exec_pairs"}
    for weights, global_seqs in (
        (MANTIS_V2_1B_DOMAIN_WEIGHTS, 16),
        (MANTIS_V2_1B_DOMAIN_WEIGHTS, 32),
        (MANTIS_V2_1B_COOLDOWN_WEIGHTS, 32),
    ):
        debt: dict[str, float] = {}
        totals: Counter[str] = Counter()
        n_steps = 200
        for _ in range(n_steps):
            counts = cumulative_counts(weights, paired, global_seqs, debt)
            assert sum(counts.values()) == global_seqs
            assert all(counts[d] % 2 == 0 for d in paired)
            totals.update(counts)
        lua_share = totals["lua_oss"] / (n_steps * global_seqs)
        assert totals["lua_oss"] > 0
        assert lua_share == pytest.approx(weights["lua_oss"], abs=2.0 / (n_steps * global_seqs))
