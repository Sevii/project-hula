"""Standalone CPU verification for Portia-28M (`28,247,401` params).

Verifies:
  1. Exact full-width parameter count (28,247,401), `(4, 6, 8)` depth triple & 12.0 MiB BF16 KV cache @ T=2,048
  2. Strict block-causal zero-leakage training mask, `role == 2` anchor pinning & `<|eos|>` doc-boundary canvas masking
  3. Lossless self-speculative multi-token block decoding (`generate_block_speculative` == greedy `generate_asymmetric`)
  4. CPU BF16 autocast forward & backward (multi-token and single-token) + `max_seq_len` extended RoPE boundary
  5. Disjoint MuonAdamW `param_groups()` hygiene + step-0/step-1 non-zero grads on ALL Future-Canvas params
  6. Asymmetric C=0 prefill, cached decode parity, packed-doc isolation & `active_mask`-invariant diagnostics
  7. Checkpointed vs. uncheckpointed BPTT gradient & exact MoE `_load_total` parity (`top_k=2`)
  8. Zero-training kill-switches (`causal`, `diagonal_isolated`) & `causal_interventions()`

Run from repo root:
    .venv/bin/python -m scripts.check_portia28
"""

from __future__ import annotations

import math
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models.portia28 import (
    PORTIA28_EXACT_PARAMS,
    Portia28ModelConfig,
    Portia28Transformer,
)
from models.portia28.model import _build_training_block_plan
from shared.blocks import compute_doc_ids
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.model_api import causal_interventions
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Portia28ModelConfig:
    base = {
        "vocab_size": 128,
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


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter count, depth_triple, causal interventions & 12.0 MiB KV cache
    full_cfg = Portia28ModelConfig()
    assert full_cfg.expected_param_count() == PORTIA28_EXACT_PARAMS
    assert full_cfg.depth_triple == (4, 6, 8)
    full_model = Portia28Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == PORTIA28_EXACT_PARAMS, f"Expected {PORTIA28_EXACT_PARAMS:,}, got {actual_params:,}"
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024
    c_eval, interventions = causal_interventions(full_model)
    assert c_eval == 6 and [name for name, _ in interventions] == ["causal", "diagonal_isolated"]

    # 2. Optimizer param_groups hygiene
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    cv_f = full_model.canvas
    muon_ids = {
        id(cv_f.w_canvas_init.weight),
        id(cv_f.w_q.weight),
        id(cv_f.w_k.weight),
        id(cv_f.w_v.weight),
        id(cv_f.w_o.weight),
        id(cv_f.w_gate.weight),
        id(cv_f.w_up.weight),
        id(cv_f.w_down.weight),
    }
    nodecay_ids = {
        id(cv_f.e_horizon),
        id(cv_f.b_rel),
        id(cv_f.q_norm.weight),
        id(cv_f.k_norm.weight),
        id(cv_f.canvas_attn_norm.weight),
        id(cv_f.canvas_ffn_norm.weight),
        id(cv_f.w_accept.weight),
        id(cv_f.w_accept.bias),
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
    c6_mflops = full_cfg.training_flops_per_token(2048, 6) / 1e6
    del full_model, cache, cv_f

    # 3. Block-causal zero-leakage training mask + exact role==2 anchor pinning
    model = Portia28Transformer(_tiny_cfg()).train()
    x_pin = torch.randint(2, 128, (1, 20))
    roles_pin = torch.full((1, 20), ROLE_PROMPT, dtype=torch.uint8)
    roles_pin[:, 5:13] = ROLE_ANSWER  # exact 8-token answer span starting at pos 5!
    anc, pos, sv, inv = _build_training_block_plan(
        1, 20, 8, doc_ids=None, aux_roles=roles_pin, phase_u=3, device=torch.device("cpu")
    )
    assert 5 in anc[0].tolist()
    assert inv[0, 5].item() % 8 == 0  # pinned to exact slot w=0!
    assert pos.numel() <= 20
    assert bool((inv[0, roles_pin[0] == ROLE_ANSWER] >= 0).all().item())
    assert int(sv.sum().item()) == int((inv >= 0).sum().item())

    # Future EOS invariance: inserting <|eos|> at pos 3 cannot change pos 0..3 logits
    x_eos_a = torch.randint(2, 128, (1, 16))
    x_eos_b = x_eos_a.clone()
    x_eos_b[0, 3] = 1
    with torch.no_grad(), patch("models.portia28.model.torch.randint", return_value=torch.tensor([0])):
        le1, _, _ = model(x_eos_a, cycles=4, intra_doc_mask=True)
        le2, _, _ = model(x_eos_b, cycles=4, intra_doc_mask=True)
        torch.testing.assert_close(le1[:, :4], le2[:, :4], atol=1e-6, rtol=0)

    # Horizon discount check: direct loss matches gamma**w weighted CE
    m_hz = Portia28Transformer(_tiny_cfg(accept_loss_coeff=0.0)).train()
    xh = torch.randint(2, 128, (1, 16))
    yh = torch.randint(2, 128, (1, 16))
    lh, lossh, _ = m_hz(xh, yh, cycles=4, aux_roles=torch.full_like(xh, ROLE_ANSWER))
    hw_exp = m_hz.cfg.horizon_gamma ** (torch.arange(16) % 8)
    ce_exp = F.cross_entropy(lh[0], yh[0], reduction="none")
    torch.testing.assert_close(lossh, (ce_exp * hw_exp).sum() / hw_exp.sum())

    # Zero target leakage test: mutating tokens 6..12 INSIDE answer block [5..12] leaves logits[:, 5:13] bit-exact!
    x_pin_alt = x_pin.clone()
    x_pin_alt[:, 6:13] = torch.randint(2, 128, (1, 7))
    with torch.no_grad():
        torch.manual_seed(99)
        lp1, _, _ = model(x_pin, cycles=4, aux_roles=roles_pin, intra_doc_mask=False)
        torch.manual_seed(99)
        lp2, _, _ = model(x_pin_alt, cycles=4, aux_roles=roles_pin, intra_doc_mask=False)
        torch.testing.assert_close(lp1[:, 5:13], lp2[:, 5:13], atol=1e-5, rtol=1e-5)

    # 4. CPU BF16 autocast forward & backward (multi-token, single-token, and exact max_seq_len boundary)
    bf16_m = Portia28Transformer(_tiny_cfg()).train()
    for seq_t in (16, 1):
        bf16_m.zero_grad(set_to_none=True)
        xb = torch.randint(2, 128, (1, seq_t))
        yb = torch.randint(2, 128, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lb, loss_b, _ = bf16_m(xb, targets=yb, cycles=4, intra_doc_mask=False)
        assert lb is not None and loss_b is not None and torch.isfinite(loss_b)
        loss_b.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf16_m.parameters())

    # 5. Step-0 non-zero grads on ALL Future-Canvas params + step-1 full wake-up via MuonAdamW
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    x = torch.randint(2, 128, (2, 16))
    y = torch.randint(2, 128, (2, 16))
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
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6
    opt.zero_grad(set_to_none=True)

    # 6. Asymmetric C=0 prefill, cached decode parity, lossless speculative block decode & doc isolation
    model.eval()
    ids = torch.randint(2, 128, (1, 16))
    for cyc in (0, 2, 4, 6):
        with torch.no_grad():
            full_logits = model(ids, cycles=cyc, intra_doc_mask=False)[0]
            kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
            assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
            cached_last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
            torch.testing.assert_close(cached_last, full_logits[:, -1:], atol=1e-5, rtol=1e-5)

    # Exact max_seq_len boundary eval (RoPE extends cleanly to max_seq_len + canvas_width)
    with torch.no_grad():
        max_out = model(torch.randint(2, 128, (1, 64)), cycles=2, intra_doc_mask=False)[0]
        assert max_out is not None and torch.isfinite(max_out).all()

    # Lossless self-speculative multi-token block decoding == greedy generate_asymmetric bit-for-bit!
    greedy = model.generate_asymmetric(ids[:, :10], max_new_tokens=10, cycles_answer=4)
    spec_aggr, stats_aggr = model.generate_block_speculative(
        ids[:, :10], max_new_tokens=10, cycles_answer=4, accept_threshold=0.0
    )
    spec_mid, _ = model.generate_block_speculative(
        ids[:, :10], max_new_tokens=10, cycles_answer=4, accept_threshold=0.5
    )
    assert torch.equal(spec_aggr, greedy) and torch.equal(spec_mid, greedy)
    assert stats_aggr["draft_steps"] >= 1.0

    doc_ids = torch.randint(2, 128, (2, 24))
    doc_ids[0, 11] = 1
    doc_ids[1, 11:] = doc_ids[0, 11:]
    doc_ids[1, :11] = torch.randint(2, 128, (11,))
    with torch.no_grad():
        doc_logits = model(doc_ids, cycles=4, intra_doc_mask=True)[0]
        torch.testing.assert_close(doc_logits[0, 12:], doc_logits[1, 12:], atol=1e-5, rtol=1e-5)
        # Cached packed-doc isolation matches full-sequence eval
        kv_doc = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(doc_ids[:, :-1], cycles=0, cache=kv_doc, prefix_only=True, intra_doc_mask=True)
        c_doc = model(doc_ids[:, -1:], cycles=4, cache=kv_doc, intra_doc_mask=True)[0][:, 0]
        torch.testing.assert_close(c_doc[0], c_doc[1], atol=1e-6, rtol=0)
        torch.testing.assert_close(c_doc, doc_logits[:, -1], atol=1e-5, rtol=1e-5)

        mask = torch.zeros(1, 16, dtype=torch.bool)
        mask[:, :8] = True
        ids_alt = ids.clone()
        ids_alt[:, 8:] = torch.randint(2, 128, (1, 8))
        l1, _, d1 = model(ids, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
        l2, _, d2 = model(ids_alt, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
        torch.testing.assert_close(l1[:, :8], l2[:, :8], atol=1e-5, rtol=1e-5)
        for k, v1 in d1.items():
            if isinstance(v1, float):
                assert math.isclose(v1, d2[k], rel_tol=1e-5, abs_tol=1e-6), f"Masked diag {k} drifted: {v1} vs {d2[k]}"
            else:
                assert v1 == d2[k]

    # 7. Checkpointed vs. uncheckpointed BPTT gradient & exact MoE load-count parity (top_k=2)
    ref_m = Portia28Transformer(_tiny_cfg(grad_checkpoint_burrow=False)).train()
    ckpt_m = Portia28Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
    ckpt_m.load_state_dict(ref_m.state_dict())
    with patch("models.portia28.model.torch.randint", return_value=torch.tensor([0])):
        for m_cur in (ref_m, ckpt_m):
            m_cur.reset_load_stats()
            _, loss_c, _ = m_cur(x, targets=y, cycles=4, track_load=True)
            assert loss_c is not None
            loss_c.backward()
    for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), ckpt_m.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
    expected_loads = 4 * 2 * 16 * 2
    assert ref_m.base.burrow_core.moe._load_total.item() == expected_loads
    assert ckpt_m.base.burrow_core.moe._load_total.item() == expected_loads

    # 8. Kill-switches: causal & diagonal_isolated
    with torch.no_grad():
        base_out = model(ids, cycles=4, intra_doc_mask=False)[0]
        causal_out = model(ids, cycles=4, intra_doc_mask=False, canvas_mode="causal")[0]
        iso_out = model(ids, cycles=4, intra_doc_mask=False, canvas_mode="diagonal_isolated")[0]
        assert not torch.equal(base_out, causal_out) and not torch.equal(base_out, iso_out)
        blk_c, _ = model.forward_canvas_block(ids, cycles=4, canvas_mode="causal", intra_doc_mask=False)
        blk_d, _ = model.forward_canvas_block(ids, cycles=4, canvas_mode="diagonal_isolated", intra_doc_mask=False)
        assert not torch.equal(blk_c, blk_d)

    print(
        f"PASS check_portia28 | params={actual_params:,} (53.88 MiB BF16) | "
        f"depth_triple={full_cfg.depth_triple} | W=8 bidirectional future canvas | "
        f"KV=12.0 MiB | C6={c6_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
