"""Architecture, block-causal zero-leakage, role==2 pinning, speculative block decode & kill-switch tests for Portia-28M."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from models.mantis50.training import _gradients, build_optimizer
from models.portia28 import (
    PORTIA28_EXACT_PARAMS,
    Portia28ModelConfig,
    Portia28TrainConfig,
    Portia28Transformer,
)
from models.portia28.model import _build_training_block_plan
from models.trapdoor24.icot import _icot_aux_roles
from shared.blocks import compute_doc_ids
from shared.data import Microbatch, ROLE_ANSWER, ROLE_PROMPT, StepBatch
from shared.model_api import final_hidden
from shared.muon import MuonAdamW
from shared.posttrain.sft import _microbatch_forward_kwargs, _train_forward_kwargs


def tiny(**overrides) -> Portia28ModelConfig:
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
        "canvas_width": 8,
        "d_ff_canvas": 96,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Portia28ModelConfig(**base)


def test_full_width_exact_param_count_kv_depth_triple_and_structure():
    cfg = Portia28ModelConfig()
    assert cfg.expected_param_count() == PORTIA28_EXACT_PARAMS
    assert cfg.depth_triple == (4, 6, 8)
    model = Portia28Transformer(cfg)
    assert model.count_parameters() == PORTIA28_EXACT_PARAMS
    assert len(model.base.sync_core) == 1
    assert model.compare is None
    assert model.base.burrow_core.mhc is not None
    assert model.canvas.e_horizon.shape == (8, 512)
    assert model.canvas.b_rel.shape == (8, 8)

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024


def test_block_causal_zero_leakage_role2_pinning_and_doc_boundary_cuts():
    torch.manual_seed(0)
    model = Portia28Transformer(tiny()).train()

    # 1. Exact ROLE_ANSWER pinning + strict zero target leakage inside pinned answer block [5..12]
    x = torch.randint(2, 64, (1, 22))
    roles = torch.full((1, 22), ROLE_PROMPT, dtype=torch.uint8)
    roles[:, 5:13] = ROLE_ANSWER
    roles[:, 18:22] = ROLE_ANSWER

    anc, pos, sv, inv = _build_training_block_plan(
        1, 22, 8, doc_ids=None, aux_roles=roles, phase_u=3, device=torch.device("cpu")
    )
    assert 5 in anc[0].tolist() and 18 in anc[0].tolist()
    assert inv[0, 5].item() % 8 == 0 and inv[0, 18].item() % 8 == 0
    assert pos.numel() <= 22
    assert bool((inv[0, roles[0] == ROLE_ANSWER] >= 0).all().item())
    assert int(sv.sum().item()) == int((inv >= 0).sum().item())

    # Mutating future tokens 6..12 inside answer block [5..12] MUST NOT leak into logits[:, 5:13]
    x_alt = x.clone()
    x_alt[:, 6:13] = torch.randint(2, 64, (1, 7))
    with torch.no_grad():
        torch.manual_seed(123)
        l1, _, _ = model(x, cycles=4, aux_roles=roles, intra_doc_mask=False)
        torch.manual_seed(123)
        l2, _, _ = model(x_alt, cycles=4, aux_roles=roles, intra_doc_mask=False)
        torch.testing.assert_close(l1[:, 5:13], l2[:, 5:13], atol=1e-5, rtol=1e-5)

    # 2. Packed-document boundary cuts: no block crosses <|eos|> (id=1), and doc 0 never leaks into doc 1
    ids_pack = torch.randint(2, 64, (2, 24))
    ids_pack[0, 9] = 1
    ids_pack[1, 9:] = ids_pack[0, 9:]
    ids_pack[1, :9] = torch.randint(2, 64, (9,))
    doc_ids = compute_doc_ids(ids_pack, eos_id=1)
    anc_d, pos_d, sv_d, _ = _build_training_block_plan(
        2, 24, 8, doc_ids=doc_ids, aux_roles=None, phase_u=0, device=torch.device("cpu")
    )
    # Every valid slot in every block must share doc_ids with its block anchor
    for bi in range(2):
        for mi in range(anc_d.shape[1]):
            a = int(anc_d[bi, mi].item())
            for wi in range(8):
                if bool(sv_d[bi, mi, wi].item()):
                    p = int(pos_d[bi, mi, wi].item())
                    assert doc_ids[bi, p].item() == doc_ids[bi, a].item()

    with torch.no_grad():
        torch.manual_seed(77)
        l_pack, _, _ = model(ids_pack, cycles=4, intra_doc_mask=True)
        torch.testing.assert_close(l_pack[0, 10:], l_pack[1, 10:], atol=1e-5, rtol=1e-5)


def test_bf16_autocast_forward_backward_max_len_and_single_token_cache_bypass(monkeypatch):
    torch.manual_seed(5)
    model = Portia28Transformer(tiny()).train()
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

    # Full max_seq_len=64 eval succeeds with extended RoPE table (pos 63 + 7 = 70 < 72)
    model.eval()
    with torch.no_grad():
        out_max = model(torch.randint(2, 64, (1, 64)), cycles=2, intra_doc_mask=False)[0]
        assert out_max is not None and torch.isfinite(out_max).all()

    # Single-token & cycles=0 must NOT invoke grouped_weight_cache
    called: list[int] = []
    orig_cache = model.base.burrow_core.moe.grouped_weight_cache
    monkeypatch.setattr(model.base.burrow_core.moe, "grouped_weight_cache", lambda *a, **kw: called.append(1) or orig_cache(*a, **kw))
    with model._moe_weight_cache(torch.device("cuda"), n_tokens=1, cycles=6):
        pass
    with model._moe_weight_cache(torch.device("cuda"), n_tokens=32, cycles=0):
        pass
    assert called == []


def test_diagnostics_respect_active_mask():
    torch.manual_seed(23)
    model = Portia28Transformer(tiny()).eval()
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
        assert "canvas_accept_prob_mean" in d1
        for key, val1 in d1.items():
            if isinstance(val1, float):
                assert val1 == pytest.approx(d2[key], rel=1e-5, abs=1e-6), f"{key} changed under masked suffix"
            else:
                assert val1 == d2[key]


def test_param_groups_single_coverage_muon_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Portia28Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    cv = model.canvas
    muon_ids = {
        id(cv.w_canvas_init.weight),
        id(cv.w_q.weight),
        id(cv.w_k.weight),
        id(cv.w_v.weight),
        id(cv.w_o.weight),
        id(cv.w_gate.weight),
        id(cv.w_up.weight),
        id(cv.w_down.weight),
    }
    nodecay_ids = {
        id(cv.e_horizon),
        id(cv.b_rel),
        id(cv.q_norm.weight),
        id(cv.k_norm.weight),
        id(cv.canvas_attn_norm.weight),
        id(cv.canvas_ffn_norm.weight),
        id(cv.w_accept.weight),
        id(cv.w_accept.bias),
    }
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in muon_ids:
                assert g["use_muon"] and math.isclose(g["lr_mult"], 0.7)
            if id(p) in nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0

    opt = MuonAdamW(groups, muon_lr=3e-3, adam_lr=4e-4)
    x = torch.randint(2, 64, (2, 16))
    y = torch.randint(2, 64, (2, 16))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, loss, _ = model(x, targets=y, cycles=4, track_load=True)
        assert logits is not None and loss is not None
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith("canvas."):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_asymmetric_prefill_cached_decode_speculative_parity_and_doc_isolation():
    torch.manual_seed(7)
    model = Portia28Transformer(tiny()).eval()
    ids = torch.randint(2, 64, (1, 14))

    for cyc in (0, 2, 4, 6):
        with torch.no_grad():
            full = model(ids, cycles=cyc, intra_doc_mask=False)[0]
            kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
            assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
            last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
            torch.testing.assert_close(last, full[:, -1:], atol=1e-5, rtol=1e-5)

    # Lossless self-speculative multi-token block decoding matches greedy generate_asymmetric bit-for-bit!
    gen = model.generate_asymmetric(ids[:, :8], max_new_tokens=10, cycles_answer=4, compare_options=None)
    assert gen.shape[0] == 1 and 1 <= gen.shape[1] <= 10
    for thresh in (0.0, 0.5, 0.99):
        spec, stats = model.generate_block_speculative(
            ids[:, :8], max_new_tokens=10, cycles_answer=4, accept_threshold=thresh
        )
        assert torch.equal(spec, gen), f"Speculative mismatch at accept_threshold={thresh}"
        assert stats["draft_steps"] >= 1.0

    with pytest.raises(ValueError, match="compare_options"):
        model.generate_asymmetric(ids[:, :8], max_new_tokens=1, cycles_answer=4, compare_options={"bad": True})

    # Packed-document isolation in eval mode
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
    ref = Portia28Transformer(tiny(grad_checkpoint_burrow=False)).train()
    ckp = Portia28Transformer(tiny(grad_checkpoint_burrow=True)).train()
    ckp.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (2, 16))
    y = torch.randint(2, 64, (2, 16))
    with patch("models.portia28.model.torch.randint", return_value=torch.tensor([0])):
        for m in (ref, ckp):
            m.reset_load_stats()
            _, loss, _ = m(x, targets=y, cycles=4, track_load=True)
            assert loss is not None
            loss.backward()

    for (_, p1), (_, p2) in zip(ref.named_parameters(), ckp.named_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)

    expected_loads = 4 * 2 * 16 * 2
    assert ref.base.burrow_core.moe._load_total.item() == expected_loads
    assert ckp.base.burrow_core.moe._load_total.item() == expected_loads

    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=4, return_diagnostics=True)
        assert diag is not None and diag["canvas_width"] == 8

        for kw in (
            {"canvas_mode": "causal"},
            {"canvas_mode": "diagonal_isolated"},
            {"collapse_lanes": True},
        ):
            alt, _, _ = ref(x, cycles=4, **kw)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)

        # On full W=8 block logits, causal differs from diagonal_isolated across future slots w=1..7
        blk_c, _ = ref.forward_canvas_block(x[:1], cycles=4, canvas_mode="causal", intra_doc_mask=False)
        blk_d, _ = ref.forward_canvas_block(x[:1], cycles=4, canvas_mode="diagonal_isolated", intra_doc_mask=False)
        assert not torch.equal(blk_c, blk_d)


@torch.no_grad()
def test_future_eos_cannot_change_anchor_prediction():
    torch.manual_seed(1729)
    model = Portia28Transformer(tiny()).train()
    x = torch.randint(2, 64, (1, 16))
    y = x.clone()
    y[0, 3] = 1
    for phase in (0, 1, 2, 3, 5):
        with patch("models.portia28.model.torch.randint", return_value=torch.tensor([phase])):
            a = model(x, cycles=4, intra_doc_mask=True, active_mask=x != 1)[0]
            b = model(y, cycles=4, intra_doc_mask=True, active_mask=y != 1)[0]
        torch.testing.assert_close(a[:, :3], b[:, :3], atol=1e-6, rtol=0)
        if phase < 3:
            torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-6, rtol=0)


def test_horizon_discount_reaches_pretraining_gradients_and_direct_loss():
    torch.manual_seed(1729)
    model = Portia28Transformer(tiny()).train()
    cfg = Portia28TrainConfig(device="cpu")
    opt = build_optimizer(cfg, model)
    x = torch.randint(2, 64, (1, 16))
    y = torch.randint(2, 64, (1, 16))
    roles = torch.full_like(x, ROLE_ANSWER)
    mb = Microbatch(x, y, torch.ones_like(x).float(), roles, ["synth"], x != 1)
    batch = StepBatch([mb], 16.0, 16, {ROLE_ANSWER: 16.0})
    gradients = []
    for gamma in (1.0, 0.92):
        model.cfg.horizon_gamma = gamma
        torch.manual_seed(11)
        _gradients(cfg, model, opt, batch, 4)
        gradients.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    assert not torch.equal(*gradients), "Changing gamma left every gradient identical"

    # Direct forward(x, targets=y) matches exact horizon-weighted CE
    model_ce = Portia28Transformer(tiny(accept_loss_coeff=0.0)).train()
    logits, loss, _ = model_ce(x, y, cycles=4, aux_roles=roles)
    assert logits is not None and loss is not None
    weights = model_ce.cfg.horizon_gamma ** (torch.arange(16) % 8)
    ce = F.cross_entropy(logits[0], y[0], reduction="none")
    torch.testing.assert_close(loss, (ce * weights).sum() / weights.sum())


@pytest.mark.parametrize("method", ["forward", "forward_canvas_block"])
@torch.no_grad()
def test_cached_packed_documents_are_isolated(method):
    torch.manual_seed(1729)
    model = Portia28Transformer(tiny()).eval()
    x = torch.randint(2, 64, (1, 16)).repeat(2, 1)
    x[:, 3] = 1
    x[1, :3] = torch.tensor([8, 12, 19])
    full = model(x, cycles=4, intra_doc_mask=True)[0][:, -1]
    torch.testing.assert_close(full[0], full[1], atol=1e-6, rtol=0)
    cache = model.make_cache(batch_size=2, dtype=torch.float32, device="cpu")
    model(x[:, :-1], cache=cache, cycles=0, prefix_only=True, intra_doc_mask=True)
    cached = getattr(model, method)(x[:, -1:], cache=cache, cycles=4, intra_doc_mask=True)[0][:, 0]
    torch.testing.assert_close(cached[0], cached[1], atol=1e-6, rtol=0)
    torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_sft_and_icot_first_answer_label_sees_full_prompt():
    torch.manual_seed(1729)
    model = Portia28Transformer(tiny()).train()
    x = torch.randint(2, 64, (1, 24))
    y = x.clone()
    y[:, 9:15] = torch.randint(2, 64, (1, 6))

    # 1. Shared SFT/RLOO forward kwargs keep exact full prompt context & eval parity
    with patch("models.portia28.model.torch.randint", return_value=torch.tensor([0])):
        a = final_hidden(model, x, **_train_forward_kwargs(model))[0]
        b = final_hidden(model, y, **_train_forward_kwargs(model))[0]
    model.eval()
    a_eval = final_hidden(model, x, **_train_forward_kwargs(model))[0]
    b_eval = final_hidden(model, y, **_train_forward_kwargs(model))[0]
    torch.testing.assert_close(a, a_eval, atol=1e-6, rtol=0)
    eval_delta = (a_eval[:, 14] - b_eval[:, 14]).abs().max().item()
    train_delta = (a[:, 14] - b[:, 14]).abs().max().item()
    assert eval_delta > 1e-5 and train_delta > 1e-5

    # 2. SFT microbatch kwargs and iCoT helper both pin index 14 as ROLE_ANSWER in strided mode
    labels = torch.full((1, 24), -100, dtype=torch.long)
    labels[:, 14:] = torch.randint(2, 64, (1, 10))
    mb_kw = _microbatch_forward_kwargs(model, {}, labels)
    assert "aux_roles" in mb_kw and int(mb_kw["aux_roles"][0, 14].item()) == ROLE_ANSWER
    icot_roles = _icot_aux_roles(x, labels != -100, pad_id=0)
    assert icot_roles is not None and int(icot_roles[0, 14].item()) == ROLE_ANSWER

    model.train()
    with patch("models.portia28.model.torch.randint", return_value=torch.tensor([0])):
        a_strided = model(x, cycles=4, aux_roles=icot_roles, intra_doc_mask=False)[0]
        b_strided = model(y, cycles=4, aux_roles=icot_roles, intra_doc_mask=False)[0]
    assert (a_strided[:, 14] - b_strided[:, 14]).abs().max().item() > 1e-5


@torch.no_grad()
def test_speculative_first_token_matches_greedy_near_tie():
    torch.manual_seed(7)
    model = Portia28Transformer(tiny()).eval()
    prompt = torch.randint(2, 64, (1, 8))
    top_id = int(model.generate_asymmetric(prompt, 1).item())
    alt_id = next(tid for tid in range(2, 64) if tid != top_id and tid not in prompt.tolist())
    # Give an unused token an almost identical output row to the greedy top token.
    weight = model.tok_emb.weight
    weight[alt_id].copy_(weight[top_id])
    weight[alt_id, 0] -= 2e-9
    greedy = model.generate_asymmetric(prompt, 1)
    speculative, _ = model.generate_block_speculative(prompt, 1)
    assert torch.equal(greedy, speculative), (greedy.tolist(), speculative.tolist())

    # Slot 0 of forward_canvas_block is bit-exact identical to forward(t=1)
    kv_a = model.make_cache(batch_size=1, dtype=torch.float32, device="cpu")
    kv_b = model.make_cache(batch_size=1, dtype=torch.float32, device="cpu")
    model(prompt[:, :-1], cycles=0, cache=kv_a, prefix_only=True)
    model(prompt[:, :-1], cycles=0, cache=kv_b, prefix_only=True)
    l_fwd = model(prompt[:, -1:], cycles=4, cache=kv_a)[0][:, 0]
    l_blk, _ = model.forward_canvas_block(prompt[:, -1:], cycles=4, cache=kv_b)
    torch.testing.assert_close(l_blk[:, 0], l_fwd, atol=0, rtol=0)


def test_all_phases_reach_second_plain_document():
    x = torch.full((1, 24), 2)
    x[0, 3] = 1
    docs = compute_doc_ids(x, 1)
    horizons = set()
    for phase in range(8):
        _, _, _, inv = _build_training_block_plan(
            1, 24, 8, doc_ids=docs, aux_roles=None, phase_u=phase, device=torch.device("cpu")
        )
        assert inv[0, 12].item() >= 0
        horizons.add(int(inv[0, 12]) % 8)
    assert horizons == set(range(8))


def test_canvas_row_budget_under_uneven_packing():
    for divisor in (9, 1):
        docs = torch.zeros(4, 2048, dtype=torch.long)
        docs[0] = torch.arange(2048) // divisor
        for phase in (0, 3):
            _, positions, valid, _ = _build_training_block_plan(
                4, 2048, 8, doc_ids=docs, aux_roles=None, phase_u=phase, device=torch.device("cpu")
            )
            assert positions.numel() <= docs.numel(), (positions.numel(), valid.sum().item())


@torch.no_grad()
def test_masked_diagnostics_are_chunk_invariant():
    torch.manual_seed(7)
    model = Portia28Transformer(tiny(eval_chunk_tokens=8)).eval()
    x = torch.randint(2, 64, (1, 24))
    for active in (torch.arange(24)[None] < 8, torch.arange(24)[None] < 11):
        model.cfg.eval_chunk_tokens = 24
        full = model.routing_diagnostics(x, active)
        for chunk in (5, 8):
            model.cfg.eval_chunk_tokens = chunk
            chunked = model.routing_diagnostics(x, active)
            assert chunked == pytest.approx(full, abs=1e-6)
