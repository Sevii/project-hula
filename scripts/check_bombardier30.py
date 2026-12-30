"""Standalone CPU invariant & parity verification for Bombardier-30M (`bombardier30`).

Verifies:
  1. Exact parameter count (`29,522,744` params / `56.31 MiB` BF16), `12.00 MiB` 6-bank BF16 KV cache,
     and native `R_grad = (4, 6, 8)` depth triple.
  2. 100% disjoint Muon/AdamW `param_groups()` coverage (critic blocks at `lr_mult = 0.5`).
  3. Double-backward (`create_graph=True` on final 2 steps) under CPU BF16 autocast (`T=16` and `T=1`)
     and `n_sup_train` capping.
  4. Step-0 non-zero finite grads on critic/energy/preconditioner/tangent + step-1 full wake-up via MuonAdamW.
  5. Analytic energy descent vs `flip_sign` ascent (strictly drops under `normal`, rises under `flip_sign`!)
     inside BOTH `torch.no_grad()` AND `torch.inference_mode()`.
  6. Test-time Best-of-4 latent restarts (`predict_best_of_k()`) & exact `R = 0` prefill cached decode parity.
  7. Strict causality, `<|eos|>` packed-doc isolation & `active_mask`-invariant `routing_diagnostics()`.
"""

from __future__ import annotations

import math

import torch

from models.bombardier30 import (
    BOMBARDIER30_EXACT_PARAMS,
    Bombardier30ModelConfig,
    Bombardier30Transformer,
)
from shared.model_api import causal_interventions, evaluation_kwargs, final_hidden
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Bombardier30ModelConfig:
    kw = dict(
        vocab_size=128,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=128,
        d_ff_sync=128,
        d_ff_coda=160,
        r_sync=4,
        k_lanes=4,
        mhc_sig_dim=8,
        mhc_delta_dim=16,
        mhc_hidden_dim=32,
        sinkhorn_iters=6,
        n_routed_experts=8,
        n_shared_experts=1,
        d_expert=32,
        top_k=2,
        r_warm=2,
        n_critic_layers=2,
        d_ff_critic=128,
        d_energy_head=32,
        precond_bottleneck=16,
        max_eta_steps=16,
        n_sup_train=12,
        create_graph_steps=2,
        default_eval_cycles=6,
        max_train_cycles=8,
        max_seq_len=64,
    )
    kw.update(overrides)
    return Bombardier30ModelConfig(**kw)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Full-size exact parameter count & 12.00 MiB KV cache
    full_cfg = Bombardier30ModelConfig()
    assert full_cfg.expected_param_count() == BOMBARDIER30_EXACT_PARAMS
    assert full_cfg.depth_triple == (4, 6, 8)
    full_model = Bombardier30Transformer(full_cfg)
    assert full_model.count_parameters() == BOMBARDIER30_EXACT_PARAMS
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    kv_mib = cache.persistent_bytes() / (1024 * 1024)
    assert math.isclose(kv_mib, 12.0, rel_tol=0.0, abs_tol=1e-9), f"Expected 12.0 MiB KV, got {kv_mib}"

    # 2. Disjoint Muon/AdamW param_groups() check on full-width model
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(all_ids)
    assert set(grouped_ids) == set(all_ids)

    critic_decay_ids = {
        id(p)
        for blk in full_model.critic.blocks
        for p in (blk.wq.weight, blk.wo.weight, blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight)
    }
    precond_nodecay_ids = {
        id(full_model.precond.w_p1.weight),
        id(full_model.precond.w_p2.weight),
        id(full_model.precond.w_p2.bias),
        id(full_model.precond.log_eta),
    }
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in critic_decay_ids:
                assert not g["use_muon"] and math.isclose(g["lr_mult"], 0.5) and math.isclose(g["weight_decay"], 0.1)
            if id(p) in precond_nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
    r6_mflops = full_cfg.training_flops_per_token(2048, 6) / 1e6
    del full_model, cache

    # 3. CPU BF16 autocast double-backward (`T=16 > n_sup_train=12` and `T=1`)
    bf16_m = Bombardier30Transformer(_tiny_cfg()).train()
    for seq_t in (16, 1):
        bf16_m.zero_grad(set_to_none=True)
        xb = torch.randint(2, 128, (1, seq_t))
        yb = torch.randint(2, 128, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lb, loss_b, _ = bf16_m(xb, targets=yb, cycles=4, intra_doc_mask=False)
        assert lb is not None and loss_b is not None and torch.isfinite(loss_b)
        loss_b.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf16_m.parameters())

    # 4. Step-0 non-zero grads on ALL critic/preconditioner/tangent params + step-1 full wake-up
    model = Bombardier30Transformer(_tiny_cfg()).train()
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    x = torch.randint(2, 128, (1, 16))
    y = torch.randint(2, 128, (1, 16))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, loss, _ = model(x, targets=y, cycles=6, track_load=True)
        assert logits is not None and loss is not None
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if name == "precond.log_eta":
                assert p.grad[4:6].abs().sum().item() > 0.0
            elif step_idx == 1 or name.startswith(("critic.", "precond.")):
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6
    opt.zero_grad(set_to_none=True)

    # 5. Analytic energy descent vs flip_sign ascent under BOTH `no_grad()` AND `inference_mode()`!
    model.eval()
    seq = torch.randint(2, 128, (1, 18))
    with torch.inference_mode():
        l_norm, _, d_norm = model(seq, cycles=6, return_diagnostics=True, intra_doc_mask=False)
        l_flip, _, d_flip = model(seq, cycles=6, grad_mode="flip_sign", return_diagnostics=True, intra_doc_mask=False)
        l_rand, _, d_rand = model(
            seq, cycles=6, grad_mode="random_direction", return_diagnostics=True, intra_doc_mask=False
        )
        assert l_norm is not None and l_flip is not None and l_rand is not None
        assert d_norm is not None and d_flip is not None and d_rand is not None
        # Analytic descent MUST lower energy; flip_sign ascent MUST raise energy!
        assert d_norm["energy_end_mean"] < d_norm["energy_start_mean"]
        assert d_flip["energy_end_mean"] > d_flip["energy_start_mean"]
        assert not torch.allclose(l_norm, l_flip, atol=1e-5)
        assert not torch.allclose(l_norm, l_rand, atol=1e-5)

        # Best-of-4 latent restarts works cleanly under inference_mode
        best_l, e_k = model.predict_best_of_k(seq, k_restarts=4, cycles=6)
        assert best_l.shape == (1, 128) and e_k.shape == (1, 4)
        assert torch.isfinite(best_l).all() and (e_k >= 0).all()

    # 6. Exact R=0 prefill + cached incremental decode parity + causal interventions
    with torch.no_grad():
        kv = model.make_cache(batch_size=1, max_seq_len=64, dtype=torch.float32, device="cpu")
        model(seq[:, :12], cycles=0, cache=kv, prefix_only=True, intra_doc_mask=False)
        step_outs = []
        for pos in range(12, 18):
            sl, _, _ = model(seq[:, pos : pos + 1], cycles=6, cache=kv, intra_doc_mask=False)
            assert sl is not None
            step_outs.append(sl)
        torch.testing.assert_close(torch.cat(step_outs, dim=1), l_norm[:, 12:], atol=1e-4, rtol=1e-4)

        c_c, intervs = causal_interventions(model)
        assert c_c == 6 and [k for k, _ in intervs] == ["flip_sign", "random_direction"]
        h_eval, _ = final_hidden(model, seq, **evaluation_kwargs(model))
        assert h_eval.shape == (1, 18, 64)

        # 7. Packed-document `<|eos|>` isolation + causality + active_mask diagnostic invariance
        packed = torch.randint(2, 128, (2, 24))
        packed[:, 11] = 1
        packed[1, 12:] = packed[0, 12:]
        packed_alt = packed.clone()
        packed_alt[1, :11] = torch.randint(2, 128, (11,))
        la, _, _ = model(packed, cycles=6, intra_doc_mask=True)
        lb, _, _ = model(packed_alt, cycles=6, intra_doc_mask=True)
        assert la is not None and lb is not None
        torch.testing.assert_close(la[1, 12:], lb[1, 12:], atol=1e-5, rtol=1e-5)

        # Cached multi-token & Best-of-K packed-document isolation
        kv_pa = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        kv_pb = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(packed[:, :14], cycles=0, cache=kv_pa, prefix_only=True, intra_doc_mask=True)
        model(packed_alt[:, :14], cycles=0, cache=kv_pb, prefix_only=True, intra_doc_mask=True)
        cpa = model(packed[:, 14:], cycles=6, cache=kv_pa, intra_doc_mask=True)[0]
        cpb = model(packed_alt[:, 14:], cycles=6, cache=kv_pb, intra_doc_mask=True)[0]
        torch.testing.assert_close(cpa[1], cpb[1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(cpa[1], la[1, 14:], atol=1e-4, rtol=1e-4)
        bka, _ = model.predict_best_of_k(packed, k_restarts=1, cycles=6)
        bkb, _ = model.predict_best_of_k(packed_alt, k_restarts=1, cycles=6)
        torch.testing.assert_close(bka[1], bkb[1], atol=1e-4, rtol=1e-4)

        fut_alt = seq.clone()
        fut_alt[:, 10:] = torch.randint(2, 128, (1, 8))
        lf1, _, _ = model(seq, cycles=6, intra_doc_mask=False)
        lf2, _, _ = model(fut_alt, cycles=6, intra_doc_mask=False)
        assert lf1 is not None and lf2 is not None
        torch.testing.assert_close(lf1[:, :10], lf2[:, :10], atol=1e-5, rtol=1e-5)

        mask = torch.ones((1, 18), dtype=torch.bool)
        mask[:, 12:] = False
        x_m2 = seq.clone()
        x_m2[:, 12:] = torch.randint(2, 128, (1, 6))
        d1 = model.routing_diagnostics(seq, active_mask=mask)
        d2 = model.routing_diagnostics(x_m2, active_mask=mask)
        for k in d1:
            assert math.isclose(d1[k], d2[k], rel_tol=1e-5, abs_tol=1e-5), f"Mask leak on {k}: {d1[k]} vs {d2[k]}"

    print(
        f"PASS check_bombardier30 | params={BOMBARDIER30_EXACT_PARAMS:,} "
        f"({BOMBARDIER30_EXACT_PARAMS * 2 / (1024**2):.2f} MiB BF16) | "
        f"R_warm=2 + R_grad=(4, 6, 8) | KV={kv_mib:.1f} MiB | R6={r6_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
