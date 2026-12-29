"""Standalone CPU invariant & parity verification for PistolShrimp-26M (`pistolshrimp26`).

Verifies:
  1. Exact parameter count (`26,355,776` params / `50.27 MiB` BF16), `depth_triple=(8, 12, 16)`, and
     ultra-compact live decode cache (`0.16 MiB <= 0.53 MiB` BF16 @ `B=1`, raw Stage-1 KV evicted).
  2. 100% disjoint Muon/AdamW `param_groups()` coverage (zero 1D/embedding/seed/router/anchor in Muon).
  3. Segment-boundary causality: `.role.bin` prompt-end trigger, `chunk_size` plain-stream folding,
     strict `<|eos|>` document isolation, and zero future target leakage.
  4. CPU BF16 autocast forward & backward (`T=32` with answer trigger and `T=1`).
  5. Step-0 non-zero finite gradients across all 3 stages + step-1 full wake-up via MuonAdamW.
  6. Inverted-Trapdoor cached decode parity (including `local_window` ring wrap-around!).
  7. Zero-training kill-switches (`zero_loops`, `mask_pistons`) & `causal_interventions()`.
  8. `active_mask`-invariant `routing_diagnostics()`.
"""

from __future__ import annotations

import math

import torch

from models.pistolshrimp26 import (
    PISTOLSHRIMP26_EXACT_PARAMS,
    PistolShrimp26ModelConfig,
    PistolShrimp26Transformer,
)
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.model_api import causal_interventions, evaluation_kwargs, final_hidden
from shared.muon import MuonAdamW


def _tiny_cfg() -> PistolShrimp26ModelConfig:
    return PistolShrimp26ModelConfig(
        vocab_size=128,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_enc_blocks=2,
        d_ff_enc=128,
        n_pistons=8,
        anchor_bottleneck=16,
        n_routed_experts=8,
        n_shared_experts=1,
        d_expert=32,
        top_k=2,
        local_window=8,
        d_ff_dec=160,
        chunk_size=8,
        stage1_aux_loss_coeff=0.10,
        default_eval_cycles=4,
        max_train_cycles=6,
        max_seq_len=64,
    )


def main() -> None:
    torch.manual_seed(1729)

    # 1. Full-size exact parameter count & <= 0.53 MiB live decode cache
    full_cfg = PistolShrimp26ModelConfig()
    assert full_cfg.expected_param_count() == PISTOLSHRIMP26_EXACT_PARAMS
    assert full_cfg.depth_triple == (8, 12, 16)
    full_model = PistolShrimp26Transformer(full_cfg)
    assert full_model.count_parameters() == PISTOLSHRIMP26_EXACT_PARAMS
    cache = full_model.make_cache(batch_size=1, dtype=torch.bfloat16)
    kv_mib = cache.persistent_bytes() / (1024 * 1024)
    assert kv_mib <= 0.53 and math.isclose(kv_mib, 0.15625, rel_tol=0.0, abs_tol=1e-9)

    # 2. Disjoint Muon/AdamW param_groups() check on full-width model
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(all_ids)
    assert set(grouped_ids) == set(all_ids)

    pc = full_model.piston_core
    core_muon_ids = {
        id(pc.self_wq.weight),
        id(pc.self_wk.weight),
        id(pc.self_wv.weight),
        id(pc.self_wo.weight),
        id(pc.verify_xattn.wq.weight),
        id(pc.verify_xattn.wo.weight),
        id(pc.moe.shared_w_gate.weight),
        id(pc.moe.shared_w_up.weight),
        id(pc.moe.shared_w_down.weight),
        id(pc.moe.w_gate),
        id(pc.moe.w_up),
        id(pc.moe.w_down),
    }
    adam_decay_ids = {
        id(pc.sync_anchor.w_down.weight),
        id(pc.sync_anchor.w_up.weight),
        id(pc.moe.router.weight),
    }
    adam_nodecay_ids = {
        id(full_model.tok_emb.weight),
        id(full_model.p_seed),
        id(pc.sync_anchor.w_up.bias),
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
    r12_mflops = full_cfg.training_flops_per_token(2048, 12) / 1e6
    del full_model, cache, pc

    # 3. CPU BF16 autocast forward & backward (plain chunked stream, role==2 trigger, and T=1)
    bf16_m = PistolShrimp26Transformer(_tiny_cfg()).train()
    for seq_t, use_roles in ((20, False), (20, True), (1, False)):
        bf16_m.zero_grad(set_to_none=True)
        xb = torch.randint(2, 128, (1, seq_t))
        yb = torch.randint(2, 128, (1, seq_t))
        roles = None
        if use_roles:
            roles = torch.full((1, seq_t), ROLE_PROMPT, dtype=torch.uint8)
            roles[:, 10:] = ROLE_ANSWER
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lb, loss_b, _ = bf16_m(xb, targets=yb, cycles=4, aux_roles=roles, intra_doc_mask=False)
        assert lb is not None and loss_b is not None and torch.isfinite(loss_b)
        loss_b.backward()
        if seq_t > 1:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf16_m.parameters())

    # 4. Step-0 non-zero finite grads across all 3 stages + step-1 full wake-up via MuonAdamW
    model = PistolShrimp26Transformer(_tiny_cfg()).train()
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    x = torch.randint(2, 128, (2, 24))
    y = torch.randint(2, 128, (2, 24))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, loss, _ = model(x, targets=y, cycles=4, track_load=True)
        assert logits is not None and loss is not None
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or "sync_anchor.w_down" not in name:
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.piston_core.moe.load_balance_bias.mean().abs().item() < 1e-6
    opt.zero_grad(set_to_none=True)

    # 5. Inverted-Trapdoor cached decode parity (crossing local_window=8 ring wrap-around!)
    model.eval()
    with torch.no_grad():
        p_len = 14
        ans_len = 12  # > local_window=8, forces full ring wrap-around!
        seq = torch.randint(2, 128, (1, p_len + ans_len))
        full_l, _, _ = model(seq, cycles=4, prompt_end=p_len - 1, intra_doc_mask=False)
        assert full_l is not None

        kv = model.make_cache(batch_size=1)
        pre_l, _, _ = model(seq[:, :p_len], cycles=4, cache=kv, intra_doc_mask=False)
        assert pre_l is not None and kv.has_pistons
        torch.testing.assert_close(pre_l[:, -1:], full_l[:, p_len - 1 : p_len], atol=1e-4, rtol=1e-4)

        step_outs = []
        for pos in range(p_len, p_len + ans_len):
            sl, _, _ = model(seq[:, pos : pos + 1], cycles=0, cache=kv, intra_doc_mask=False)
            assert sl is not None
            step_outs.append(sl)
        torch.testing.assert_close(torch.cat(step_outs, dim=1), full_l[:, p_len:], atol=1e-4, rtol=1e-4)

        # Role-marked prompt > chunk_size matches explicit prompt_end and cached prefill/decode
        roles_long = torch.full_like(seq, ROLE_PROMPT, dtype=torch.uint8)
        roles_long[:, p_len - 1 :] = ROLE_ANSWER
        marked_l, _, _ = model(seq, cycles=4, aux_roles=roles_long, intra_doc_mask=False)
        assert marked_l is not None
        torch.testing.assert_close(marked_l[:, p_len - 1 :], full_l[:, p_len - 1 :], atol=1e-4, rtol=1e-4)

        # Multi-token cached decode matches single-step decode across ring wrap-around
        kv_blk = model.make_cache(batch_size=1)
        model(seq[:, :p_len], cycles=4, cache=kv_blk, intra_doc_mask=False)
        blk_l, _, _ = model(seq[:, p_len:], cycles=0, cache=kv_blk, intra_doc_mask=False)
        assert blk_l is not None
        torch.testing.assert_close(blk_l, torch.cat(step_outs, dim=1), atol=1e-4, rtol=1e-4)

        # Cached prefill returns full [B, T, D], keeps pre-trigger causal, and honors intra_doc_mask
        assert pre_l.shape[:2] == seq[:, :p_len].shape
        seq_pre_alt = seq[:, :p_len].clone()
        seq_pre_alt[0, -1] = 5 if int(seq_pre_alt[0, -1].item()) != 5 else 6
        pre_l_alt = model(seq_pre_alt, cycles=4, cache=model.make_cache(batch_size=1), intra_doc_mask=False)[0]
        torch.testing.assert_close(pre_l[:, :-1], pre_l_alt[:, :-1], atol=1e-5, rtol=1e-5)

        # Streaming past encoder max_seq_len=64
        full_prompt = torch.randint(2, 128, (1, model.cfg.max_seq_len))
        streamed = model.generate_asymmetric(full_prompt, max_new_tokens=8, cycles_answer=4, eos_id=None)
        assert streamed.shape == (1, 8)

        # 6. Zero-training kill-switches (`zero_loops` & `mask_pistons`)
        prompt = seq[:, :p_len]
        l_norm, _, _ = model(prompt, cycles=4, intra_doc_mask=False)
        l_zero, _, _ = model(prompt, cycles=4, piston_mode="zero_loops", intra_doc_mask=False)
        l_mask, _, _ = model(prompt, cycles=4, piston_mode="mask_pistons", intra_doc_mask=False)
        assert l_norm is not None and l_zero is not None and l_mask is not None
        assert not torch.allclose(l_norm[:, -1:], l_zero[:, -1:], atol=1e-5)
        assert not torch.allclose(l_norm[:, -1:], l_mask[:, -1:], atol=1e-5)

        c_c, intervs = causal_interventions(model)
        assert c_c == 4 and [k for k, _ in intervs] == ["zero_loops", "mask_pistons"]
        h_eval, _ = final_hidden(model, prompt, **evaluation_kwargs(model))
        assert h_eval.shape == (1, p_len, 64)

        # 7. Strict causality, `<|eos|>` packed-doc isolation & active_mask diagnostic invariance
        packed = torch.randint(2, 128, (2, 32))
        packed[:, 15] = 1
        packed[1, 16:] = packed[0, 16:]
        packed_alt = packed.clone()
        packed_alt[1, :15] = torch.randint(2, 128, (15,))
        la, _, _ = model(packed, cycles=4, intra_doc_mask=True)
        lb, _, _ = model(packed_alt, cycles=4, intra_doc_mask=True)
        assert la is not None and lb is not None
        torch.testing.assert_close(la[1, 16:], lb[1, 16:], atol=1e-5, rtol=1e-5)

        # Future causality (mutating tokens >= 12 leaves logits[:, :12] bit-exact)
        fut_alt = seq.clone()
        fut_alt[:, 12:] = torch.randint(2, 128, (1, seq.shape[1] - 12))
        lf1, _, _ = model(seq, cycles=4, intra_doc_mask=False)
        lf2, _, _ = model(fut_alt, cycles=4, intra_doc_mask=False)
        assert lf1 is not None and lf2 is not None
        torch.testing.assert_close(lf1[:, :12], lf2[:, :12], atol=1e-5, rtol=1e-5)

        # Active-mask diagnostic invariance (masking entire second chunk [16..23] leaves diagnostics bit-exact)
        x_m1 = torch.randint(2, 128, (1, 24))
        x_m2 = x_m1.clone()
        x_m2[:, 16:] = torch.randint(2, 128, (1, 8))
        mask = torch.ones((1, 24), dtype=torch.bool)
        mask[:, 16:] = False
        d1 = model.routing_diagnostics(x_m1, active_mask=mask)
        d2 = model.routing_diagnostics(x_m2, active_mask=mask)
        for k in ("h_enc_rms", "h_dec_rms", "piston_rms", "n_active_segments"):
            assert math.isclose(d1[k], d2[k], rel_tol=1e-6, abs_tol=1e-6), f"Mask leak on {k}: {d1[k]} vs {d2[k]}"

    print(
        f"PASS check_pistolshrimp26 | params={PISTOLSHRIMP26_EXACT_PARAMS:,} "
        f"({PISTOLSHRIMP26_EXACT_PARAMS * 2 / (1024**2):.2f} MiB BF16) | "
        f"depth_triple=(8, 12, 16) | 32 pistons + 128-tok ring | live KV={kv_mib:.3f} MiB | "
        f"R12={r12_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
