"""Standalone CPU invariant & parity verification for Archerfish-33M (`archerfish33`).

Verifies:
  1. Exact parameter count (`32,308,929` params / `61.62 MiB` BF16), `12.00 MiB` 6-bank BF16 KV cache,
     `depth_triple=(4, 6, 8)`, and QR-orthogonal `p_offsets` (`RMS = 0.25`).
  2. 100% disjoint Muon/AdamW `param_groups()` coverage.
  3. CPU BF16 autocast forward & backward (`T=16` and `T=1`) + gated WTA diversity loss (`wta_max_tokens`).
  4. Step-0 non-zero finite grads on seeder, 48-expert core, fitness (`w_fit2.bias` included!), fork & repulsion
     + step-1 full wake-up via MuonAdamW + zero-centered load-balance bias.
  5. Exact `R = 0` prompt prefill + hard SMC cached decode parity & chunked `P*T x T` SDPA equivalence.
  6. Zero-training kill-switches (`no_prune_uniform`, `single_particle`) & `causal_interventions()`.
  7. Strict causality, `<|eos|>` packed-doc isolation & `active_mask`-invariant `routing_diagnostics()`.
"""

from __future__ import annotations

import math

import torch

from models.archerfish33 import (
    ARCHERFISH33_EXACT_PARAMS,
    Archerfish33ModelConfig,
    Archerfish33Transformer,
)
from shared.model_api import causal_interventions, evaluation_kwargs, final_hidden
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Archerfish33ModelConfig:
    kw = dict(
        vocab_size=128,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=128,
        d_ff_sync=128,
        d_ff_coda=160,
        r_sync=2,
        anchor_bottleneck=16,
        n_routed_experts=8,
        n_shared_experts=1,
        d_expert=32,
        top_k=2,
        n_particles=4,
        repel_rank=16,
        fit_hidden=32,
        fork_hidden=32,
        wta_max_tokens=16,
        q_chunk_tokens=8,
        default_eval_cycles=6,
        max_train_cycles=8,
        max_seq_len=64,
        grad_checkpoint_burrow=False,
    )
    kw.update(overrides)
    return Archerfish33ModelConfig(**kw)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Full-size exact parameter count, 12.00 MiB KV cache, QR-orthogonal p_offsets
    full_cfg = Archerfish33ModelConfig()
    assert full_cfg.expected_param_count() == ARCHERFISH33_EXACT_PARAMS
    assert full_cfg.depth_triple == (4, 6, 8)
    full_model = Archerfish33Transformer(full_cfg)
    assert full_model.count_parameters() == ARCHERFISH33_EXACT_PARAMS
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16)
    kv_mib = cache.persistent_bytes() / (1024 * 1024)
    assert math.isclose(kv_mib, 12.0, rel_tol=0.0, abs_tol=1e-9), f"Expected 12.0 MiB KV, got {kv_mib}"

    po = full_model.p_offsets.detach().float()
    row_rms = po.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(row_rms, torch.full_like(row_rms, 0.25), atol=1e-5, rtol=1e-5)
    gram = po @ po.T
    off_mask = ~torch.eye(full_cfg.n_particles, dtype=torch.bool)
    assert gram[off_mask].abs().max().item() < 1e-4

    # 2. Disjoint Muon/AdamW param_groups() check on full-width model
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(all_ids)
    assert set(grouped_ids) == set(all_ids)

    core_muon_ids = {
        id(full_model.burrow_wq.weight),
        id(full_model.burrow_wo.weight),
        id(full_model.particle_moe.shared_w_gate.weight),
        id(full_model.particle_moe.shared_w_up.weight),
        id(full_model.particle_moe.shared_w_down.weight),
        id(full_model.particle_moe.w_gate),
        id(full_model.particle_moe.w_up),
        id(full_model.particle_moe.w_down),
        id(full_model.tournament.w_v_repel.weight),
    }
    adam_decay_ids = {
        id(full_model.sync_anchor.w_down.weight),
        id(full_model.sync_anchor.w_up.weight),
        id(full_model.particle_anchor.w_down.weight),
        id(full_model.particle_anchor.w_up.weight),
        id(full_model.particle_moe.router.weight),
        id(full_model.w_seed_gain.weight),
        id(full_model.tournament.w_qk_repel.weight),
        id(full_model.fitness.w_q_fit.weight),
        id(full_model.fitness.w_fit1.weight),
        id(full_model.fitness.w_fit2.weight),
        id(full_model.tournament.w_fork1.weight),
        id(full_model.tournament.w_fork2.weight),
    }
    adam_nodecay_ids = {
        id(full_model.tok_emb.weight),
        id(full_model.p_offsets),
        id(full_model.fitness.w_fit2.bias),
    }
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in core_muon_ids:
                assert g["use_muon"] and math.isclose(g["lr_mult"], 0.7)
            if id(p) in adam_decay_ids:
                assert not g["use_muon"] and math.isclose(g["weight_decay"], 0.1)
            if id(p) in adam_nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
    r6_mflops = full_cfg.training_flops_per_token(2048, 6) / 1e6
    del full_model, cache

    # 3. CPU BF16 autocast forward & backward (`T=16` and `T=1`) with checkpointing ON
    bf16_m = Archerfish33Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
    for seq_t in (16, 1):
        bf16_m.zero_grad(set_to_none=True)
        xb = torch.randint(2, 128, (1, seq_t))
        yb = torch.randint(2, 128, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lb, loss_b, _ = bf16_m(xb, targets=yb, cycles=4, intra_doc_mask=False)
        assert lb is not None and loss_b is not None and torch.isfinite(loss_b)
        loss_b.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf16_m.parameters())

    # 4. Step-0 non-zero grads on ALL SMC modules (incl. w_fit2.bias!) + step-1 full wake-up
    model = Archerfish33Transformer(_tiny_cfg()).train()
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
        logits, loss, _ = model(x, targets=y, cycles=6, track_load=True)
        assert logits is not None and loss is not None
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or "anchor.w_down" not in name:
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.particle_moe.load_balance_bias.mean().abs().item() < 1e-6
    opt.zero_grad(set_to_none=True)

    # 5. Exact R=0 prefill + hard SMC cached decode parity + chunked P*T x T equivalence
    model.eval()
    with torch.no_grad():
        seq = torch.randint(2, 128, (1, 18))
        full_l, _, _ = model(seq, cycles=6, intra_doc_mask=False)
        assert full_l is not None

        # Chunking invariance (`q_chunk_tokens=4` vs `q_chunk_tokens=64`)
        prev_chunk = model.cfg.q_chunk_tokens
        model.cfg.q_chunk_tokens = 4
        model.fitness.q_chunk_tokens = 4
        chunk_l, _, _ = model(seq, cycles=6, intra_doc_mask=False)
        model.cfg.q_chunk_tokens = prev_chunk
        model.fitness.q_chunk_tokens = prev_chunk
        assert chunk_l is not None
        torch.testing.assert_close(chunk_l, full_l, atol=1e-5, rtol=1e-5)

        kv = model.make_cache(batch_size=1, max_seq_len=64)
        model(seq[:, :12], cycles=0, cache=kv, prefix_only=True, intra_doc_mask=False)
        step_outs = []
        for pos in range(12, 18):
            sl, _, _ = model(seq[:, pos : pos + 1], cycles=6, cache=kv, intra_doc_mask=False)
            assert sl is not None
            step_outs.append(sl)
        torch.testing.assert_close(torch.cat(step_outs, dim=1), full_l[:, 12:], atol=1e-4, rtol=1e-4)

        # 6. Zero-training kill-switches (`no_prune_uniform`, `single_particle`)
        l_np, _, _ = model(seq, cycles=6, smc_mode="no_prune_uniform", intra_doc_mask=False)
        l_sp, _, diag_sp = model(
            seq, cycles=6, smc_mode="single_particle", return_diagnostics=True, intra_doc_mask=False
        )
        assert l_np is not None and l_sp is not None and diag_sp is not None
        assert not torch.allclose(full_l, l_np, atol=1e-5)
        assert not torch.allclose(full_l, l_sp, atol=1e-5)
        assert math.isclose(diag_sp["particle_mean_offdiag_cos"], 1.0, abs_tol=1e-4)

        c_c, intervs = causal_interventions(model)
        assert c_c == 6 and [k for k, _ in intervs] == ["no_prune_uniform", "single_particle"]
        h_eval, _ = final_hidden(model, seq, **evaluation_kwargs(model))
        assert h_eval.shape == (1, 18, 64)

        # 7. Packed-document `<|eos|>` isolation (uncached & cached) + causality + active_mask diagnostic invariance
        packed = torch.randint(2, 128, (2, 24))
        packed[:, 11] = 1
        packed[1, 12:] = packed[0, 12:]
        packed_alt = packed.clone()
        packed_alt[1, :11] = torch.randint(2, 128, (11,))
        la, _, _ = model(packed, cycles=6, intra_doc_mask=True)
        lb, _, _ = model(packed_alt, cycles=6, intra_doc_mask=True)
        assert la is not None and lb is not None
        torch.testing.assert_close(la[1, 12:], lb[1, 12:], atol=1e-5, rtol=1e-5)

        kv_p = model.make_cache(batch_size=2, max_seq_len=24)
        model(packed[:, :12], cycles=0, cache=kv_p, prefix_only=True, intra_doc_mask=True)
        cached_p = torch.cat(
            [model(packed[:, pos : pos + 1], cycles=6, cache=kv_p, intra_doc_mask=True)[0] for pos in range(12, 24)],
            dim=1,
        )
        torch.testing.assert_close(cached_p[0], cached_p[1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(cached_p, la[:, 12:], atol=1e-4, rtol=1e-4)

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
        y_m = torch.randint(2, 128, (1, 18))
        d1 = model.routing_diagnostics(seq, active_mask=mask, targets=y_m)
        d2 = model.routing_diagnostics(x_m2, active_mask=mask, targets=y_m)
        assert 1.0 <= d1["particle_surviving_ancestors"] <= model.cfg.n_particles / 2
        assert "particle_oracle_acc" in d1 and "particle_wta_win_entropy_norm" in d1
        for k in d1:
            assert math.isclose(d1[k], d2[k], rel_tol=1e-6, abs_tol=1e-6), f"Mask leak on {k}: {d1[k]} vs {d2[k]}"

    print(
        f"PASS check_archerfish33 | params={ARCHERFISH33_EXACT_PARAMS:,} "
        f"({ARCHERFISH33_EXACT_PARAMS * 2 / (1024**2):.2f} MiB BF16) | "
        f"depth_triple=(4, 6, 8) | P=8 SMC particles | KV={kv_mib:.1f} MiB | R6={r6_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
