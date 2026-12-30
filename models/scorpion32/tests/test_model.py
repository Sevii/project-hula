"""Architecture, orthogonal belief projection, conflict/twin supervision, BF16 & kill-switch tests for Scorpion-32M."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.scorpion32 import (
    SCORPION32_EXACT_PARAMS,
    Scorpion32ModelConfig,
    Scorpion32Transformer,
)
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.muon import MuonAdamW


def tiny(**overrides) -> Scorpion32ModelConfig:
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
        "skeptic_n_routed_experts": 6,
        "skeptic_d_expert": 32,
        "skeptic_top_k": 1,
        "referee_hidden": 32,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Scorpion32ModelConfig(**base)


def test_full_width_exact_param_count_kv_depth_triple_and_structure():
    cfg = Scorpion32ModelConfig()
    assert cfg.expected_param_count() == SCORPION32_EXACT_PARAMS
    assert cfg.depth_triple == (6, 9, 12)
    model = Scorpion32Transformer(cfg)
    assert model.count_parameters() == SCORPION32_EXACT_PARAMS
    assert len(model.base.sync_core) == 1
    assert model.compare is None
    assert model.base.burrow_core.mhc is not None
    assert model.skeptic.moe.n_routed_experts == 16
    assert model.skeptic.moe.n_shared_experts == 0
    assert model.skeptic.moe.top_k == 1

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024
    assert cfg.belief_probe_flops_per_token(0) == 0.0
    assert cfg.belief_probe_flops_per_token(9) == pytest.approx(9 * 2 * 8192 * 512)
    assert cfg.training_flops_per_token(2048, 9) / 1e6 == pytest.approx(507.404, abs=1e-2)


def test_orthogonal_belief_projection_and_skeptic_modes(monkeypatch):
    torch.manual_seed(0)
    model = Scorpion32Transformer(tiny()).eval()
    x = torch.randint(2, 64, (1, 10))

    captured_u_orth: list[torch.Tensor] = []
    orig_skeptic = model.skeptic.forward

    def spy_skeptic(u_orth, *args, **kwargs):
        captured_u_orth.append(u_orth.detach().clone())
        return orig_skeptic(u_orth, *args, **kwargs)

    monkeypatch.setattr(model.skeptic, "forward", spy_skeptic)

    # Normal mode: Skeptic input u_orth is strictly orthogonal to provisional top-1 belief embedding
    # We verify by checking u_orth against the nearest top-1 belief vector on step 0
    with torch.no_grad():
        base_out, _, base_diag = model(x, cycles=2, return_diagnostics=True, intra_doc_mask=False)
        assert len(captured_u_orth) == 2
        # For every token, check orthogonality directly via hook on referee (where u_pos is passed!)
        captured_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        orig_ref = model.referee.forward

        def spy_ref(u_pos, u_neg, **kwargs):
            captured_pairs.append((u_pos.detach().clone(), captured_u_orth[-1].clone()))
            return orig_ref(u_pos, u_neg, **kwargs)

        monkeypatch.setattr(model.referee, "forward", spy_ref)
        model(x, cycles=2, intra_doc_mask=False)
        for u_pos, u_orth in captured_pairs:
            h_probe = model.base.final_norm(u_pos, "torch")
            top1 = F.linear(h_probe, model.tok_emb.weight).argmax(dim=-1)
            v_b = F.normalize(model.tok_emb.weight[top1].float(), dim=-1, eps=1e-6)
            dot = (u_orth.float() * v_b).sum(dim=-1)
            assert dot.abs().max().item() < 1e-5

        # Echo-chamber mode: u_orth equals +Proj_{v_belief}(u_pos) (parallel to v_belief)
        captured_pairs.clear()
        echo_out, _, _ = model(x, cycles=2, skeptic_mode="echo_chamber", intra_doc_mask=False)
        assert not torch.equal(echo_out, base_out)
        for u_pos, u_orth in captured_pairs:
            h_probe = model.base.final_norm(u_pos, "torch")
            top1 = F.linear(h_probe, model.tok_emb.weight).argmax(dim=-1)
            v_b = F.normalize(model.tok_emb.weight[top1].float(), dim=-1, eps=1e-6)
            expected_proj = (u_pos.float() * v_b).sum(dim=-1, keepdim=True) * v_b
            torch.testing.assert_close(u_orth.float(), expected_proj, atol=1e-5, rtol=1e-5)

        # Off mode: Skeptic is skipped completely and thesis_gate_mean == 1.0
        captured_u_orth.clear()
        off_out, _, off_diag = model(x, cycles=2, skeptic_mode="off", return_diagnostics=True, intra_doc_mask=False)
        assert captured_u_orth == []
        assert off_diag is not None and off_diag["thesis_gate_mean"] == pytest.approx(1.0, abs=1e-6)
        assert not torch.equal(off_out, base_out)

        # Always-veto mode: thesis_gate_mean == 0.5
        veto_out, _, veto_diag = model(
            x, cycles=2, skeptic_mode="always_veto", return_diagnostics=True, intra_doc_mask=False
        )
        assert veto_diag is not None and veto_diag["thesis_gate_mean"] == pytest.approx(0.5, abs=1e-6)
        assert not torch.equal(veto_out, base_out)


def test_role2_conflict_bce_and_twin_edit_span_supervision():
    torch.manual_seed(17)
    model = Scorpion32Transformer(tiny()).train()

    x = torch.randint(2, 64, (2, 12))
    x[1] = x[0].clone()
    x[1, 3] = (x[0, 3] + 7) % 60 + 2  # single edited prompt token
    y = torch.randint(2, 64, (2, 12))
    y[1] = y[0].clone()
    y[1, 10] = (y[0, 10] + 11) % 60 + 2  # flipped answer token
    roles_ans = torch.full((2, 12), ROLE_PROMPT, dtype=torch.uint8)
    roles_ans[:, 10:] = ROLE_ANSWER

    # 1. Twin batch with role==2 answer tokens activates BOTH conflict BCE and twin edit-span loss
    model.zero_grad(set_to_none=True)
    model(x, cycles=3, aux_targets=y, aux_roles=roles_ans, aux_domains=["reading_twins", "reading_twins"])
    aux_twin = model.consume_microbatch_aux_loss()
    assert aux_twin is not None and torch.isfinite(aux_twin) and aux_twin.item() > 0.0
    aux_twin.backward()
    assert model.referee.w_conf.weight.grad is not None and model.referee.w_conf.weight.grad.abs().sum().item() > 0.0
    assert model.skeptic.wq.weight.grad is not None and model.skeptic.wq.weight.grad.abs().sum().item() > 0.0

    # 2. Non-twin domain with role==2 activates conflict BCE only (edit-span skipped)
    model_edit_only = Scorpion32Transformer(tiny(conflict_loss_coeff=0.0, edit_span_loss_coeff=0.05)).train()
    model_edit_only(x, cycles=3, aux_targets=y, aux_roles=roles_ans, aux_domains=["prose", "prose"])
    assert model_edit_only.consume_microbatch_aux_loss() is None

    model_edit_only(x, cycles=3, aux_targets=y, aux_roles=roles_ans, aux_domains=["prontoqa", "prontoqa"])
    aux_edit = model_edit_only.consume_microbatch_aux_loss()
    assert aux_edit is not None and torch.isfinite(aux_edit) and aux_edit.item() > 0.0

    # 3. Plain prose batch without role==2 tokens yields no aux loss at all
    roles_prompt_only = torch.full((2, 12), ROLE_PROMPT, dtype=torch.uint8)
    model(x, cycles=3, aux_targets=y, aux_roles=roles_prompt_only, aux_domains=["prose", "prose"])
    assert model.consume_microbatch_aux_loss() is None

    # 4. Off-by-one regression: editing ONLY the final prompt token (whose target-aligned role is ROLE_ANSWER)
    #    MUST still produce positive edit-span loss and non-zero gradient on skeptic.wq!
    x_last = torch.tensor(
        [
            [5, 6, 7, 8, 20, 21],
            [5, 6, 7, 9, 30, 31],  # only pos 3 (final prompt token!) differs in prompt
        ],
        dtype=torch.long,
    )
    y_last = torch.tensor(
        [
            [6, 7, 8, 20, 21, 1],
            [6, 7, 9, 30, 31, 1],  # pos 3 predicts flipped answer (20 vs 30)
        ],
        dtype=torch.long,
    )
    roles_last = torch.tensor(
        [
            [ROLE_PROMPT, ROLE_PROMPT, ROLE_PROMPT, ROLE_ANSWER, ROLE_ANSWER, 3],
            [ROLE_PROMPT, ROLE_PROMPT, ROLE_PROMPT, ROLE_ANSWER, ROLE_ANSWER, 3],
        ],
        dtype=torch.uint8,
    )
    model_edit_only.zero_grad(set_to_none=True)
    model_edit_only(
        x_last,
        cycles=3,
        aux_targets=y_last,
        aux_roles=roles_last,
        aux_domains=["prontoqa", "prontoqa"],
    )
    aux_last = model_edit_only.consume_microbatch_aux_loss()
    assert aux_last is not None and torch.isfinite(aux_last) and aux_last.item() > 0.0
    aux_last.backward()
    assert model_edit_only.skeptic.wq.weight.grad is not None
    assert model_edit_only.skeptic.wq.weight.grad.abs().sum().item() > 0.0

    # 5. Unequal-length packed twin documents (shifted answer offsets) + moved token across unchanged words
    #    Doc 0: A=[10, 11, 12, 13, 14, 40, 1] (len 7), B=[10, 14, 11, 12, 13, 41, 1] (moved 14, len 7)
    #    Doc 1: A=[20, 21, 50, 1] (len 4), B=[20, 22, 23, 51, 1] (len 5, shifted answer offset!)
    raw_a = torch.tensor([10, 11, 12, 13, 14, 40, 1, 20, 21, 50, 1, 0, 0], dtype=torch.long)
    raw_ra = torch.tensor([1, 1, 1, 1, 1, 2, 3, 1, 1, 2, 3, 0, 0], dtype=torch.uint8)
    raw_b = torch.tensor([10, 14, 11, 12, 13, 41, 1, 20, 22, 23, 51, 1, 0], dtype=torch.long)
    raw_rb = torch.tensor([1, 1, 1, 1, 1, 2, 3, 1, 1, 1, 2, 3, 0], dtype=torch.uint8)
    from models.scorpion32.model import _infer_twin_edit_mask
    from shared.blocks import compute_doc_ids

    x_pack = torch.stack([raw_a[:-1], raw_b[:-1]], dim=0)
    y_pack = torch.stack([raw_a[1:], raw_b[1:]], dim=0)
    r_pack = torch.stack([raw_ra[1:], raw_rb[1:]], dim=0)
    d_pack = compute_doc_ids(x_pack, eos_id=1)
    em_pack = _infer_twin_edit_mask(x_pack, y_pack, r_pack, ["reading_twins", "reading_twins"], d_pack, None)
    # Doc 0: ONLY token 14 marked on each side (pos 4 in A, pos 1 in B) — ZERO intervening tokens [11,12,13]!
    # Doc 1: ONLY edited prompt token(s) marked (pos 8=[21] in A; pos 8,9=[22,23] in B), despite shifted answers!
    assert em_pack[0].nonzero(as_tuple=False).flatten().tolist() == [4, 8]
    assert em_pack[1].nonzero(as_tuple=False).flatten().tolist() == [1, 8, 9]


def test_conflict_supervision_requires_explicit_roles_and_excludes_ignored_targets():
    torch.manual_seed(29)
    model = Scorpion32Transformer(tiny(edit_span_loss_coeff=0.0)).train()
    x = torch.randint(2, 64, (2, 10))
    y = torch.randint(2, 64, (2, 10))

    # 1. Absent aux_roles -> NO conflict supervision, even when targets are supplied directly
    model.zero_grad(set_to_none=True)
    _, loss_no_roles, _ = model(x, targets=y, cycles=3, intra_doc_mask=False)
    assert loss_no_roles is not None
    loss_no_roles.backward()
    assert model.referee.w_conf.weight.grad is None
    assert model.referee.w_conf.bias.grad is None

    # 2. All ROLE_ANSWER targets == -100 -> strictly excluded from conflict BCE
    roles_all_ans = torch.full((2, 10), ROLE_ANSWER, dtype=torch.uint8)
    y_all_ign = torch.full((2, 10), -100, dtype=torch.long)
    model.zero_grad(set_to_none=True)
    model(x, cycles=3, aux_targets=y_all_ign, aux_roles=roles_all_ans, intra_doc_mask=False)
    assert model.consume_microbatch_aux_loss() is None

    # 3. Mixed valid and -100 targets under ROLE_ANSWER matches masking those -100 positions to ROLE_PROMPT
    y_mixed = y.clone()
    y_mixed[:, :6] = -100
    roles_masked = torch.full((2, 10), ROLE_PROMPT, dtype=torch.uint8)
    roles_masked[:, 6:] = ROLE_ANSWER

    model.zero_grad(set_to_none=True)
    model(x, cycles=3, aux_targets=y_mixed, aux_roles=roles_all_ans, intra_doc_mask=False)
    aux_mixed = model.consume_microbatch_aux_loss()
    assert aux_mixed is not None
    aux_mixed.backward()
    g_w_mixed = model.referee.w_conf.weight.grad.detach().clone()
    g_b_mixed = model.referee.w_conf.bias.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    model(x, cycles=3, aux_targets=y, aux_roles=roles_masked, intra_doc_mask=False)
    aux_clean = model.consume_microbatch_aux_loss()
    assert aux_clean is not None
    aux_clean.backward()
    torch.testing.assert_close(aux_mixed.detach(), aux_clean.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(g_w_mixed, model.referee.w_conf.weight.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(g_b_mixed, model.referee.w_conf.bias.grad, atol=1e-6, rtol=1e-6)


def test_bf16_autocast_forward_backward_and_single_token_cache_bypass(monkeypatch):
    torch.manual_seed(5)
    model = Scorpion32Transformer(tiny()).train()
    for seq_t in (32, 1):
        model.zero_grad(set_to_none=True)
        x = torch.randint(2, 64, (1, seq_t))
        y = torch.randint(2, 64, (1, seq_t))
        r = torch.full((1, seq_t), ROLE_ANSWER, dtype=torch.uint8)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, loss, _ = model(x, targets=y, cycles=4, intra_doc_mask=False, aux_roles=r)
        assert logits is not None and loss is not None
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Nonfinite BF16 grad on {name} (T={seq_t})"

    # Single-token decode & cycles=0 must NOT invoke grouped_weight_cache on either Thesis or Skeptic MoE
    called: list[str] = []
    orig_th = model.base.burrow_core.moe.grouped_weight_cache
    orig_sk = model.skeptic.moe.grouped_weight_cache

    monkeypatch.setattr(model.base.burrow_core.moe, "grouped_weight_cache", lambda *a, **kw: called.append("th") or orig_th(*a, **kw))
    monkeypatch.setattr(model.skeptic.moe, "grouped_weight_cache", lambda *a, **kw: called.append("sk") or orig_sk(*a, **kw))
    with model._moe_weight_cache(torch.device("cuda"), n_tokens=1, cycles=9):
        pass
    with model._moe_weight_cache(torch.device("cuda"), n_tokens=32, cycles=0):
        pass
    assert called == []


def test_diagnostics_respect_active_mask():
    torch.manual_seed(23)
    model = Scorpion32Transformer(tiny()).eval()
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
        assert "thesis_gate_mean" in d1 and "conflict_prob_mean" in d1
        for key, val1 in d1.items():
            if isinstance(val1, float):
                assert val1 == pytest.approx(d2[key], rel=1e-5, abs=1e-6), f"{key} changed under masked suffix"
            else:
                assert val1 == d2[key]


def test_param_groups_single_coverage_muon_hygiene_and_step0_grads():
    torch.manual_seed(1729)
    model = Scorpion32Transformer(tiny()).train()
    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen = [id(p) for g in groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    assert len(seen) == len(set(seen)) == len(expected)

    sk = model.skeptic
    rf = model.referee
    muon_ids = {id(sk.wq.weight), id(sk.wo.weight), id(sk.moe.w_gate), id(sk.moe.w_up), id(sk.moe.w_down)}
    adam_decay_ids = {id(sk.moe.router.weight), id(rf.w_ref_down.weight), id(rf.w_ref_up.weight), id(rf.w_conf.weight)}
    nodecay_ids = {id(sk.attn_norm.weight), id(sk.q_norm.weight), id(sk.mlp_norm.weight), id(rf.w_ref_up.bias), id(rf.w_conf.bias)}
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
    roles = torch.full((2, 10), ROLE_PROMPT, dtype=torch.uint8)
    roles[:, 7:] = ROLE_ANSWER
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, loss, _ = model(x, targets=y, cycles=4, track_load=True, aux_roles=roles)
        assert logits is not None and loss is not None
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith(("skeptic.", "referee.")):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6
    assert model.skeptic.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_asymmetric_prefill_cached_decode_and_doc_isolation():
    torch.manual_seed(7)
    model = Scorpion32Transformer(tiny()).eval()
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

    # Packed-document isolation: full forward, cached single-token decode, and cached multi-token decode
    ids_pack = torch.randint(2, 64, (3, 24))
    ids_pack[0, 9] = 1
    ids_pack[1, 9:] = ids_pack[0, 9:]
    ids_pack[2, :16] = ids_pack[0, :16]
    with torch.no_grad():
        logits = model(ids_pack, cycles=4, intra_doc_mask=True)[0]
        torch.testing.assert_close(logits[0, 10:], logits[1, 10:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logits[0, :16], logits[2, :16], atol=1e-5, rtol=1e-5)

        # Cached single-token decode across EOS boundary (strict isolation + full-forward parity)
        kv_tok = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        assert model(ids_pack[:2, :12], cycles=0, cache=kv_tok, prefix_only=True, intra_doc_mask=True)[0] is None
        tok_outs = [
            model(ids_pack[:2, pos : pos + 1], cycles=4, cache=kv_tok, intra_doc_mask=True)[0]
            for pos in range(12, 24)
        ]
        cached_tok = torch.cat(tok_outs, dim=1)
        torch.testing.assert_close(cached_tok[0], cached_tok[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cached_tok, logits[:2, 12:], atol=1e-5, rtol=1e-5)

        # Cached multi-token decode across EOS boundary (strict isolation + full-forward parity)
        kv_chunk = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        assert model(ids_pack[:2, :12], cycles=0, cache=kv_chunk, prefix_only=True, intra_doc_mask=True)[0] is None
        cached_multi = model(ids_pack[:2, 12:], cycles=4, cache=kv_chunk, intra_doc_mask=True)[0]
        torch.testing.assert_close(cached_multi[0], cached_multi[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cached_multi, logits[:2, 12:], atol=1e-5, rtol=1e-5)

        # Negative control: disabling intra_doc_mask leaks across EOS in cached decode
        kv_unmasked = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(ids_pack[:2, :12], cycles=0, cache=kv_unmasked, prefix_only=True, intra_doc_mask=False)
        leaked = model(ids_pack[:2, 12:], cycles=4, cache=kv_unmasked, intra_doc_mask=False)[0]
        assert (leaked[0] - leaked[1]).abs().max().item() > 1e-3


def test_checkpointing_gradient_load_parity_and_kill_switches():
    torch.manual_seed(11)
    ref = Scorpion32Transformer(tiny(grad_checkpoint_burrow=False)).train()
    ckp = Scorpion32Transformer(tiny(grad_checkpoint_burrow=True)).train()
    ckp.load_state_dict(ref.state_dict())

    x = torch.randint(2, 64, (2, 10))
    x[1] = x[0].clone()
    x[1, 2] = (x[0, 2] + 5) % 60 + 2
    y = torch.randint(2, 64, (2, 10))
    y[1] = y[0].clone()
    y[1, 8] = (y[0, 8] + 9) % 60 + 2
    roles = torch.full((2, 10), ROLE_PROMPT, dtype=torch.uint8)
    roles[:, 8:] = ROLE_ANSWER

    for m in (ref, ckp):
        m.reset_load_stats()
        _, loss, _ = m(
            x,
            targets=y,
            cycles=4,
            track_load=True,
            aux_roles=roles,
            aux_domains=["prontoqa", "prontoqa"],
        )
        assert loss is not None
        loss.backward()

    for (_, p1), (_, p2) in zip(ref.named_parameters(), ckp.named_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)

    assert ref.base.burrow_core.moe._load_total.item() == 4 * 2 * 10 * 2
    assert ckp.base.burrow_core.moe._load_total.item() == 4 * 2 * 10 * 2
    assert ref.skeptic.moe._load_total.item() == 4 * 2 * 10 * 1
    assert ckp.skeptic.moe._load_total.item() == 4 * 2 * 10 * 1

    ref.eval()
    with torch.no_grad():
        base_logits, _, diag = ref(x, cycles=6, return_diagnostics=True)
        assert diag is not None and 0.0 < diag["thesis_gate_mean"] < 1.0

        for kw in (
            {"skeptic_mode": "off"},
            {"skeptic_mode": "echo_chamber"},
            {"skeptic_mode": "always_veto"},
            {"collapse_lanes": True},
        ):
            alt, _, _ = ref(x, cycles=6, **kw)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_logits)
