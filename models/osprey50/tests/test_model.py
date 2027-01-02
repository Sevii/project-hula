"""Unit tests for Osprey-50M architecture, ring KV cache, compacted/tiled training, ROLM, and donor fork."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from models import load_model_from_ckpt
from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from models.osprey50 import (
    ANSWER_ID,
    BOS_ID,
    CLOSE_ID,
    DIRECT_ID,
    EOS_ID,
    OPEN_ID,
    OSPREY50_EXACT_PARAMS,
    REASON_ID,
    Osprey50ModelConfig,
    Osprey50Transformer,
    ROLMConfig,
    fork_raptor_checkpoint,
)
from models.osprey50.kernels.reference import (
    osprey_compare_raptor_decode_ref,
    osprey_rolm_refresh_ref,
    osprey_rolm_route_ref,
)
from models.osprey50.kernels.torch_ops import (
    osprey_compare_raptor_decode_torch,
    osprey_rolm_refresh_torch,
    osprey_rolm_route_torch,
)
from scripts.check_osprey50 import budget as ref_budget
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import causal_interventions, evaluation_kwargs, final_hidden


def tiny(**kwargs) -> Osprey50ModelConfig:
    defaults = dict(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        max_seq_len=64,
        local_window=6,
        sinkhorn_iters=3,
        default_eval_cycles=4,
        query_tile_size=4,
    )
    defaults.update(kwargs)
    return Osprey50ModelConfig(**defaults)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def test_full_param_count_rope_frequencies_cache_and_optimizer():
    cfg = Osprey50ModelConfig()
    model = Osprey50Transformer(cfg)
    assert model.count_parameters() == cfg.expected_param_count() == OSPREY50_EXACT_PARAMS == 50_068_592
    assert model.ARCH == "osprey50" and model.prefix_cycles == 0

    # Verify persistent BF16 KV cache budgets match spec: 13 MiB @ 8K, 21 MiB @ 16K, 37 MiB @ 32K.
    for length, expected_mib in ((8192, 13), (16384, 21), (32768, 37)):
        cache = model.make_cache(batch_size=1, max_seq_len=length, dtype=torch.bfloat16, device="cpu")
        assert cache.persistent_bytes() == expected_mib * 1024 * 1024

    # Verify ROLM traffic estimator matches reference check_osprey50.budget exactly.
    rcfg = ROLMConfig.four_read()
    for length in (2048, 8192, 16384, 32768):
        assert rcfg.traffic_budget_kib(length, 12) == pytest.approx(ref_budget(length, 12))

    # Verify separate local (10000^(-2j/64)) and global (1000000^(-2j/32)) RoPE tables at pos=1.
    j = torch.arange(16, dtype=torch.float32)
    expected_local = 1.0 / (10_000.0 ** (2.0 * j / 64.0))
    expected_global = 1.0 / (1_000_000.0 ** (2.0 * j / 32.0))
    torch.testing.assert_close(model.base.rope_cos[0, 0, 1, :16], expected_local.cos(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(model.global_rope_cos[0, 0, 1, :], expected_global.cos(), atol=1e-6, rtol=1e-6)
    assert model.global_rope_cos.shape == (1, 1, 32768, 16)

    # Disjoint MuonAdamW parameter groups cover every parameter.
    groups = model.param_groups(0.1, use_muon=True, core_lr_mult=0.7)
    members = [(id(p), g) for g in groups for p in g["params"]]
    assert sorted(i for i, _ in members) == sorted(map(id, model.parameters()))
    mapping = dict(members)
    for bank in (model.base.burrow_core.moe, model.compare.moe):
        assert not mapping[id(bank.router.weight)]["use_muon"]
        for mat in (bank.w_gate, bank.w_up, bank.w_down):
            assert mapping[id(mat)]["use_muon"] and mapping[id(mat)]["lr_mult"] == 0.7


def test_raptor_donor_fork_and_registry_reload(tmp_path):
    torch.manual_seed(7)
    raptor = MantisRaptorTransformer(MantisRaptorModelConfig())
    # Also verify automatic extraction of ema_state["shadow"] from a raw 1B checkpoint!
    shadow = {k: v.detach().clone().float() + 0.01 for k, v in raptor.state_dict().items() if v.is_floating_point()}
    donor_path = tmp_path / "raptor_raw_with_ema.pt"
    torch.save(
        {
            "arch": "mantis_raptor",
            "model_state_dict": raptor.state_dict(),
            "ema_state": {"decay": 0.995, "num_updates": 100, "shadow": shadow},
            "model_config": raptor.cfg.to_dict(),
            "step": 15717,
            "tokens_seen": 1_000_013_824,
            "is_ema": False,
        },
        donor_path,
    )

    out_path = tmp_path / "osprey_init.pt"
    report = fork_raptor_checkpoint(donor_path, out_path)
    assert report["param_count"] == OSPREY50_EXACT_PARAMS
    assert report["donor_is_ema"] is True and report["donor_used_ema_shadow"] is True
    assert len(report["donor_sha256"]) == 64

    loaded, ckpt = load_model_from_ckpt(out_path, device="cpu", kernel_backend="torch")
    assert isinstance(loaded, Osprey50Transformer)
    assert ckpt["arch"] == "osprey50"
    assert loaded.cfg.max_seq_len == 32_768 and loaded.cfg.local_window == 1_024
    for (n1, _), (n2, p2) in zip(raptor.named_parameters(), loaded.named_parameters(), strict=True):
        assert n1 == n2
        torch.testing.assert_close(p2, shadow[n1].to(p2.dtype), rtol=0, atol=0)

    # Check shared model_api and benchmark helpers.
    assert evaluation_kwargs(loaded) == {"cycles": 12, "intra_doc_mask": False}
    assert resolve_depth_kwargs(loaded, 9) == {"cycles": 9, "intra_doc_mask": False}
    c_eval, interventions = causal_interventions(loaded)
    assert c_eval == 9 and len(interventions) >= 4


@torch.no_grad()
def test_sliding_window_ring_cache_and_doc_isolation():
    torch.manual_seed(1729)
    cfg = tiny(max_seq_len=32, local_window=4)
    model = Osprey50Transformer(cfg).eval()

    # 1. Packed document isolation: altering doc 0 or doc 2 cannot alter doc 1 logits.
    x = torch.tensor([[8, 9, 10, 11, EOS_ID, 12, 13, 14, 15, EOS_ID, 16, 17, 18, 19]])
    y = x.clone()
    y[0, 1] = 25  # change doc 0
    z = x.clone()
    z[0, -1] = 26  # change doc 2
    base_logits = model(x, cycles=3, intra_doc_mask=True)[0]
    torch.testing.assert_close(model(y, cycles=3, intra_doc_mask=True)[0][:, 5:10], base_logits[:, 5:10], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model(z, cycles=3, intra_doc_mask=True)[0][:, :10], base_logits[:, :10], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(model(y, cycles=3, intra_doc_mask=False)[0][:, 5:10], base_logits[:, 5:10])

    # 2. Ring-buffer cached decode across multiple local_window=4 rollovers matches full forward.
    seq = torch.randint(8, 64, (1, 18))
    full_logits = model(seq, cycles=3, intra_doc_mask=False)[0]
    cache = model.make_cache(batch_size=1, max_seq_len=24, dtype=torch.float32, device="cpu")
    # Irregular prefill chunks + single-token steps crossing window rollover multiple times.
    chunks = seq.split([3, 5, 4, 2, 1, 1, 1, 1], dim=1)
    for chunk in chunks[:-1]:
        assert model(chunk, cycles=0, cache=cache, prefix_only=True)[0] is None
    last_logits = model(chunks[-1], cycles=3, cache=cache)[0]
    assert cache.seq_len == 18
    assert cache.local_k[0].shape[2] == 4
    torch.testing.assert_close(last_logits, full_logits[:, -1:], atol=2e-5, rtol=1e-4)

    # 3. Local-only control masks global memory to the local window (receptive field check).
    loc_logits = model(seq, cycles=3, intra_doc_mask=False, local_only_control=True)[0]
    assert not torch.allclose(loc_logits[:, -1:], full_logits[:, -1:])
    seq_early_edit = seq.clone()
    seq_early_edit[0, 0] = (int(seq[0, 0]) + 5) % 50 + 8
    # Position 17 has local receptive field 5 * (4 - 1) = 15 tokens -> cannot see pos 0 under local_only_control!
    loc_edit = model(seq_early_edit, cycles=3, intra_doc_mask=False, local_only_control=True)[0]
    torch.testing.assert_close(loc_edit[:, -1:], loc_logits[:, -1:], atol=1e-6, rtol=1e-6)
    # Full global attention DOES see pos 0!
    full_edit = model(seq_early_edit, cycles=3, intra_doc_mask=False, local_only_control=False)[0]
    assert not torch.allclose(full_edit[:, -1:], full_logits[:, -1:])

    # 4. final_hidden helper works cleanly.
    h, _ = final_hidden(model, seq[:, :8], cycles=3, intra_doc_mask=False)
    assert h.shape == (1, 8, cfg.d_model)


@pytest.mark.parametrize("ckpt_all", [False, True])
def test_compacted_tiled_loss_gradients_and_load_counts_parity(ckpt_all):
    torch.manual_seed(1729)
    cfg = tiny(
        max_seq_len=32,
        local_window=6,
        grad_checkpoint_frontend=ckpt_all,
        grad_checkpoint_burrow=ckpt_all,
        grad_checkpoint_tile=ckpt_all,
        query_tile_size=3,
    )
    model = Osprey50Transformer(cfg).train()

    # Batch of 2 with different supervised spans (prompt masked, work + answer active).
    inp = torch.randint(8, 64, (2, 16))
    tgt = torch.randint(8, 64, (2, 16))
    doc_ids = torch.ones((2, 16), dtype=torch.long)
    doc_ids[0, 11:] = 2  # packed second doc in row 0
    weights = torch.zeros((2, 16), dtype=torch.float32)
    weights[0, 5:11] = 1.0 / 6.0
    weights[0, 13:16] = 1.0 / 3.0
    weights[1, 10:15] = 1.0 / 5.0
    valid = weights > 0

    # Reference: uncompacted full forward with exact masked loss & router load counts.
    model.zero_grad(set_to_none=True)
    model.reset_load_stats()
    logits_full = model(inp, cycles=3, doc_ids=doc_ids, track_load=True, active_mask=valid)[0]
    flat_l = logits_full.float().reshape(-1, cfg.vocab_size)
    flat_t = tgt.reshape(-1)
    flat_v = valid.reshape(-1)
    flat_w = weights.reshape(-1)
    per_tok = F.cross_entropy(flat_l, flat_t, reduction="none")
    ref_ce_w = (per_tok * flat_w).sum()
    ref_ce_raw = (per_tok.detach() * flat_v.float()).sum()
    ref_z = (1e-4 * flat_l.logsumexp(-1).square() * flat_v.float()).sum()
    (ref_ce_w / flat_w.sum() + ref_z / flat_v.float().sum()).backward()
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    ref_a_counts = model.base.burrow_core.moe._load_counts.clone()
    ref_b_counts = model.compare.moe._load_counts.clone()

    # Compacted + tiled forward (with optional frontend/burrow/tile checkpointing).
    model.zero_grad(set_to_none=True)
    model.reset_load_stats()
    ce_w, ce_raw, active_cnt, z_sum = model.forward_tiled_loss(
        inp,
        tgt,
        weights,
        valid,
        cycles=3,
        doc_ids=doc_ids,
        z_loss_coeff=1e-4,
        query_tile_size=3,
        compact_queries=True,
        track_load=True,
    )
    assert active_cnt == int(valid.sum().item())
    torch.testing.assert_close(ce_w, ref_ce_w, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ce_raw, ref_ce_raw, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(z_sum, ref_z, atol=1e-5, rtol=1e-5)

    (ce_w / weights.sum() + z_sum / float(active_cnt)).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None
        torch.testing.assert_close(p.grad, ref_grads[name], atol=2e-4, rtol=2e-4)

    # Exact one-count-per-real-assignment router load parity (no double counts on checkpoint replay!).
    expected_votes = 3 * active_cnt * cfg.top_k
    assert int(model.base.burrow_core.moe._load_total.item()) == expected_votes
    assert int(model.compare.moe._load_total.item()) == expected_votes
    torch.testing.assert_close(model.base.burrow_core.moe._load_counts, ref_a_counts)
    torch.testing.assert_close(model.compare.moe._load_counts, ref_b_counts)


@torch.no_grad()
def test_rolm_kernels_parity_and_nonfinite_fallback():
    torch.manual_seed(1729)
    # 1. Batched kernel parity (ref vs torch vs exact SDPA on refresh, plus route and frozen_reuse).
    for bsz, n in ((1, 411), (3, 517)):
        q0 = torch.randn(bsz, 8, 64)
        q1 = torch.randn(bsz, 8, 64)
        k = torch.randn(bsz, 4, n, 64)
        v = torch.randn(bsz, 4, n, 64)
        sdpa = F.scaled_dot_product_attention(q0.unsqueeze(2), k, v, enable_gqa=True).squeeze(2)

        o_ref, q0_r, m0_r, v0_r, g0_r = osprey_rolm_refresh_ref(
            q0, k, v, header=16, tail=32, max_chunks=32, save_summary=True, summary_fp16=False
        )
        o_tch, q0_t, m0_t, v0_t, g0_t = osprey_rolm_refresh_torch(
            q0, k, v, header=16, tail=32, max_chunks=32, save_summary=True, summary_fp16=False
        )
        torch.testing.assert_close(o_ref, sdpa, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(o_tch, sdpa, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(m0_t, m0_r, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v0_t, v0_r, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g0_t, g0_r, atol=1e-5, rtol=1e-5)

        for frozen in (False, True):
            r_ref, b_ref = osprey_rolm_route_ref(
                q1, k, v, q0_r, m0_r, v0_r, g0_r, header=16, tail=32, max_chunks=32, frozen_reuse=frozen
            )
            r_tch, b_tch = osprey_rolm_route_torch(
                q1, k, v, q0_t, m0_t, v0_t, g0_t, header=16, tail=32, max_chunks=32, frozen_reuse=frozen
            )
            torch.testing.assert_close(r_tch, r_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(b_tch, b_ref)

    # 2. Cycle-1 summary skip on C=9 (1, 2, 4, 7) and nonfinite exact fallback without double KV append.
    cfg = tiny(max_seq_len=96, local_window=16, default_eval_cycles=9)
    model = Osprey50Transformer(cfg).eval()
    rcfg = ROLMConfig(enabled=True, mode="rolm", header=8, tail=16, max_chunks=8, min_route_len=32, summary_fp16=False)
    assert not rcfg.needs_summary_save(1, 9, rcfg.refresh_c9)
    assert rcfg.needs_summary_save(2, 9, rcfg.refresh_c9)

    ids = torch.randint(8, 64, (1, 48))
    cache_exact = model.make_cache(batch_size=1, max_seq_len=64, dtype=torch.float32, device="cpu")
    model.forward_hidden(ids[:, :-1], cycles=0, cache=cache_exact, prefix_only=True)
    exact_out = model(ids[:, -1:], cycles=9, cache=cache_exact, rolm_config=ROLMConfig.exact(), in_work=True)[0]

    cache_rolm = model.make_cache(batch_size=1, max_seq_len=64, dtype=torch.float32, device="cpu")
    model.forward_hidden(ids[:, :-1], cycles=0, cache=cache_rolm, prefix_only=True)
    rolm_out, _, diag = model(
        ids[:, -1:], cycles=9, cache=cache_rolm, rolm_config=rcfg, in_work=True, return_diagnostics=True
    )
    assert diag["rolm_used"] is True and diag["rolm_fallback"] is False
    assert diag["rolm_refresh_cycles"] == [1, 2, 4, 7]
    assert diag["rolm_route_cycles"] == [3, 5, 6, 8, 9]
    assert torch.isfinite(rolm_out).all()

    # Inject NaN in rolm_route to verify automatic exact fallback without double-appending KV!
    cache_fb = model.make_cache(batch_size=1, max_seq_len=64, dtype=torch.float32, device="cpu")
    model.forward_hidden(ids[:, :-1], cycles=0, cache=cache_fb, prefix_only=True)
    with patch("models.osprey50.model.get_op") as mock_get_op:
        from shared.kernels.registry import get_op as real_get_op

        def _fake_get_op(name, backend):
            if name == "osprey_rolm_route":
                def _nan_route(q, *a, **kw):
                    return torch.full_like(q, float("nan")), torch.zeros(q.shape[:2], dtype=torch.long)

                return _nan_route
            return real_get_op(name, backend)

        mock_get_op.side_effect = _fake_get_op
        fb_out, _, fb_diag = model(
            ids[:, -1:], cycles=9, cache=cache_fb, rolm_config=rcfg, in_work=True, return_diagnostics=True
        )
    assert cache_fb.seq_len == 48
    assert fb_diag["rolm_fallback"] is True
    torch.testing.assert_close(fb_out, exact_out, atol=1e-6, rtol=1e-6)


@torch.no_grad()
def test_phase_aware_generation_and_budget_enforcement():
    torch.manual_seed(1729)
    cfg = tiny(max_seq_len=64, local_window=8, default_eval_cycles=9)
    model = Osprey50Transformer(cfg).eval()
    rcfg = ROLMConfig(enabled=True, mode="rolm", header=4, tail=8, max_chunks=4, min_route_len=16, summary_fp16=False)

    # Oversized request must raise instead of silently discarding evidence.
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model.generate_osprey([BOS_ID] + [10] * 50, mode="reason", max_work_tokens=16, max_answer_tokens=8)

    # Scripted logit patch to drive a complete valid REASON -> OPEN -> work -> CLOSE -> ANSWER -> ans -> EOS rollout.
    script = iter([OPEN_ID, 20, 21, CLOSE_ID, ANSWER_ID, 30, EOS_ID])
    orig_forward = model.forward

    def _scripted_forward(*args, **kwargs):
        logits, loss, diag = orig_forward(*args, **kwargs)
        if logits is not None:
            nxt = next(script)
            logits = torch.full_like(logits, -10.0)
            logits[..., nxt] = 10.0
        return logits, loss, diag

    with patch.object(model, "forward", side_effect=_scripted_forward):
        res = model.generate_osprey(
            [BOS_ID] + [12] * 20,
            mode="reason",
            max_work_tokens=8,
            max_answer_tokens=4,
            cycles=9,
            rolm_config=rcfg,
        )
    assert res.stop_reason == "eos"
    assert res.work_ids == [20, 21] and res.answer_ids == [30]
    # OPEN predicted exact (1), then 3 in-work steps (20, 21, CLOSE) use ROLM (3), then ANSWER/30/EOS exact (3).
    assert res.rolm_steps == 3 and res.exact_steps == 4


@torch.no_grad()
def test_compare_raptor_decode_ref_torch_and_module_parity():
    torch.manual_seed(1729)
    cfg = tiny(d_model=32, d_expert=16, n_routed_experts=4, top_k=2, compare_rank=8)
    model = Osprey50Transformer(cfg).eval()
    cmp = model.compare
    lanes = torch.randn(1, 1, 4, 32)
    ref_out, _, route = cmp(lanes, mode="compare")
    assert route is not None

    from models.mantis_turbo.kernels.reference import MODE_TO_ID
    from shared.kernels.registry import get_op

    qk = cmp.qk(lanes)
    diff, context, write = get_op("mantis_compare_prep", "ref")(
        lanes,
        qk,
        cmp.read,
        cmp.write,
        cmp.read_bias,
        cmp.write_bias,
        diff_floor=cmp.diff_floor,
        eps=cmp.rmsnorm_eps,
        mode_id=MODE_TO_ID["compare"],
        out_bf16=False,
    )
    out_ref = osprey_compare_raptor_decode_ref(
        lanes,
        diff,
        context,
        write,
        route.ids,
        route.weights,
        cmp.gate.weight,
        cmp.up.weight,
        cmp.down.weight,
        cmp.moe.w_gate,
        cmp.moe.w_up,
        cmp.moe.w_down,
    )
    out_tch = osprey_compare_raptor_decode_torch(
        lanes,
        diff,
        context,
        write,
        route.ids,
        route.weights,
        cmp.gate.weight,
        cmp.up.weight,
        cmp.down.weight,
        cmp.moe.w_gate,
        cmp.moe.w_up,
        cmp.moe.w_down,
    )
    torch.testing.assert_close(out_ref, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_tch, ref_out, atol=1e-5, rtol=1e-5)
