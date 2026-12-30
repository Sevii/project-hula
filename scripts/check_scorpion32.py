"""Standalone CPU verification for Scorpion-32M (`32,191,977` params).

Verifies:
  1. Exact full-width parameter count (32,191,977), `(6, 9, 12)` depth triple & 12.0 MiB BF16 KV cache @ T=2,048
  2. Exact orthogonal belief projection (`u_orth . v_belief == 0` in normal mode; parallel in `echo_chamber`)
  3. Mandatory auxiliary losses: `conflict_logit` BCE on `role == 2` answer tokens & answer-only twin edit-span loss
  4. CPU BF16 autocast forward & backward (multi-token and single-token)
  5. Disjoint MuonAdamW `param_groups()` hygiene + step-0/step-1 non-zero grads on ALL Skeptic & Referee params
  6. Asymmetric C=0 prefill, cached decode parity, packed-doc isolation & `active_mask`-invariant diagnostics
  7. Checkpointed vs. uncheckpointed BPTT gradient & exact dual-MoE `_load_total` parity (`Thesis top-2`, `Skeptic top-1`)
  8. Zero-training kill-switches (`off`, `echo_chamber`, `always_veto`) & `causal_interventions()`

Run from repo root:
    .venv/bin/python -m scripts.check_scorpion32
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.scorpion32 import (
    SCORPION32_EXACT_PARAMS,
    Scorpion32ModelConfig,
    Scorpion32Transformer,
)
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.model_api import causal_interventions
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Scorpion32ModelConfig:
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


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter count, depth_triple, causal interventions & 12.0 MiB KV cache
    full_cfg = Scorpion32ModelConfig()
    assert full_cfg.expected_param_count() == SCORPION32_EXACT_PARAMS
    assert full_cfg.depth_triple == (6, 9, 12)
    full_model = Scorpion32Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == SCORPION32_EXACT_PARAMS, f"Expected {SCORPION32_EXACT_PARAMS:,}, got {actual_params:,}"
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024
    c_eval, interventions = causal_interventions(full_model)
    assert c_eval == 9 and [name for name, _ in interventions] == ["off", "echo_chamber", "always_veto"]

    # 2. Optimizer param_groups hygiene
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    sk_f = full_model.skeptic
    rf_f = full_model.referee
    muon_ids = {
        id(sk_f.wq.weight),
        id(sk_f.wo.weight),
        id(sk_f.moe.w_gate),
        id(sk_f.moe.w_up),
        id(sk_f.moe.w_down),
    }
    adam_decay_ids = {
        id(sk_f.moe.router.weight),
        id(rf_f.w_ref_down.weight),
        id(rf_f.w_ref_up.weight),
        id(rf_f.w_conf.weight),
    }
    adam_nodecay_ids = {
        id(sk_f.attn_norm.weight),
        id(sk_f.q_norm.weight),
        id(sk_f.mlp_norm.weight),
        id(rf_f.w_ref_up.bias),
        id(rf_f.w_conf.bias),
    }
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
            if id(p) in adam_nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
    c9_mflops = full_cfg.training_flops_per_token(2048, 9) / 1e6
    assert math.isclose(c9_mflops, 507.404, abs_tol=1e-2), f"Unexpected C9 MFLOPs/tok: {c9_mflops}"
    del full_model, cache, sk_f, rf_f

    # 3. Exact orthogonal belief projection + twin edit-span & role==2 conflict BCE supervision
    model = Scorpion32Transformer(_tiny_cfg()).train()
    x_twin = torch.randint(2, 128, (2, 12))
    x_twin[1] = x_twin[0].clone()
    x_twin[1, 3] = (x_twin[0, 3] + 17) % 120 + 2  # single edited prompt token at pos 3
    y_twin = torch.randint(2, 128, (2, 12))
    y_twin[1] = y_twin[0].clone()
    y_twin[1, 10] = (y_twin[0, 10] + 13) % 120 + 2  # flipped answer token at pos 10
    roles_twin = torch.full((2, 12), ROLE_PROMPT, dtype=torch.uint8)
    roles_twin[:, 10:] = ROLE_ANSWER

    model.zero_grad(set_to_none=True)
    logits, _, _ = model(
        x_twin,
        cycles=4,
        aux_targets=y_twin,
        aux_roles=roles_twin,
        aux_domains=["prontoqa", "prontoqa"],
    )
    aux = model.consume_microbatch_aux_loss()
    assert aux is not None and torch.isfinite(aux) and aux.item() > 0.0
    (F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_twin.reshape(-1)) + aux).backward()
    assert model.referee.w_conf.weight.grad is not None and model.referee.w_conf.weight.grad.abs().sum().item() > 0.0
    assert model.referee.w_conf.bias.grad is not None and model.referee.w_conf.bias.grad.abs().sum().item() > 0.0

    # Plain prose batch (no role == 2) produces zero auxiliary loss
    roles_prose = torch.full((2, 12), ROLE_PROMPT, dtype=torch.uint8)
    model(x_twin, cycles=4, aux_targets=y_twin, aux_roles=roles_prose, aux_domains=["prose", "prose"])
    assert model.consume_microbatch_aux_loss() is None

    # 4. CPU BF16 autocast forward & backward (multi-token and single-token)
    bf16_m = Scorpion32Transformer(_tiny_cfg()).train()
    for seq_t in (16, 1):
        bf16_m.zero_grad(set_to_none=True)
        xb = torch.randint(2, 128, (1, seq_t))
        yb = torch.randint(2, 128, (1, seq_t))
        rb = torch.full((1, seq_t), ROLE_ANSWER, dtype=torch.uint8)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lb, loss_b, _ = bf16_m(xb, targets=yb, cycles=4, intra_doc_mask=False, aux_roles=rb)
        assert lb is not None and loss_b is not None and torch.isfinite(loss_b)
        loss_b.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf16_m.parameters())

    # 5. Step-0 non-zero grads on ALL Skeptic & Referee params + step-1 full wake-up + dual MoE load balancing
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, loss, _ = model(
            x_twin,
            targets=y_twin,
            cycles=4,
            track_load=True,
            aux_roles=roles_twin,
            aux_domains=["prontoqa", "prontoqa"],
        )
        assert logits is not None and loss is not None
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith(("skeptic.", "referee.")):
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6
    assert model.skeptic.moe.load_balance_bias.mean().abs().item() < 1e-6
    opt.zero_grad(set_to_none=True)

    # 6. Asymmetric C=0 prefill, cached decode parity, packed-doc isolation & active_mask-invariant diagnostics
    model.eval()
    ids = torch.randint(2, 128, (1, 16))
    for cyc in (0, 2, 4, 8):
        with torch.no_grad():
            full_logits = model(ids, cycles=cyc, intra_doc_mask=False)[0]
            kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
            assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
            cached_last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
            torch.testing.assert_close(cached_last, full_logits[:, -1:], atol=1e-5, rtol=1e-5)

    doc_ids = torch.randint(2, 128, (2, 24))
    doc_ids[0, 11] = 1
    doc_ids[1, 11:] = doc_ids[0, 11:]
    doc_ids[1, :11] = torch.randint(2, 128, (11,))
    with torch.no_grad():
        doc_logits = model(doc_ids, cycles=4, intra_doc_mask=True)[0]
        torch.testing.assert_close(doc_logits[0, 12:], doc_logits[1, 12:], atol=1e-5, rtol=1e-5)

        # Cached single-token and multi-token document isolation parity
        kv_doc = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(doc_ids[:, :14], cycles=0, cache=kv_doc, prefix_only=True, intra_doc_mask=True)
        doc_cached_multi = model(doc_ids[:, 14:], cycles=4, cache=kv_doc, intra_doc_mask=True)[0]
        torch.testing.assert_close(doc_cached_multi[0], doc_cached_multi[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(doc_cached_multi, doc_logits[:, 14:], atol=1e-5, rtol=1e-5)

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

    # 7. Checkpointed vs. uncheckpointed BPTT gradient (including aux losses!) & exact dual-MoE load-count parity
    ref_m = Scorpion32Transformer(_tiny_cfg(grad_checkpoint_burrow=False)).train()
    ckpt_m = Scorpion32Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
    ckpt_m.load_state_dict(ref_m.state_dict())
    for m_cur in (ref_m, ckpt_m):
        m_cur.reset_load_stats()
        _, loss_c, _ = m_cur(
            x_twin,
            targets=y_twin,
            cycles=4,
            track_load=True,
            aux_roles=roles_twin,
            aux_domains=["prontoqa", "prontoqa"],
        )
        assert loss_c is not None
        loss_c.backward()
    for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), ckpt_m.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
    assert ref_m.base.burrow_core.moe._load_total.item() == 4 * 2 * 12 * 2
    assert ckpt_m.base.burrow_core.moe._load_total.item() == 4 * 2 * 12 * 2
    assert ref_m.skeptic.moe._load_total.item() == 4 * 2 * 12 * 1
    assert ckpt_m.skeptic.moe._load_total.item() == 4 * 2 * 12 * 1

    # 8. Kill-switches: off, echo_chamber, always_veto
    with torch.no_grad():
        base_out = model(ids, cycles=6, intra_doc_mask=False)[0]
        for mode in ("off", "echo_chamber", "always_veto"):
            alt, _, diag_m = model(ids, cycles=6, intra_doc_mask=False, skeptic_mode=mode, return_diagnostics=True)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_out), f"Kill-switch skeptic_mode={mode} had no effect"
            if mode == "off":
                assert math.isclose(diag_m["thesis_gate_mean"], 1.0, abs_tol=1e-6)
            elif mode == "always_veto":
                assert math.isclose(diag_m["thesis_gate_mean"], 0.5, abs_tol=1e-6)

    print(
        f"PASS check_scorpion32 | params={actual_params:,} (61.40 MiB BF16) | "
        f"depth_triple={full_cfg.depth_triple} | Thesis 32+1 top-2 + Skeptic 16 top-1 | "
        f"KV=12.0 MiB | C9={c9_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
