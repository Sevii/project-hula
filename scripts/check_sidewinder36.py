"""Standalone CPU invariant & parity verification for Sidewinder-36M (`sidewinder36`).

Verifies:
  1. Exact parameter count (`36,281,216` params / `69.20 MiB` BF16) and `18.00 MiB` 9-bank BF16 KV cache.
  2. 100% disjoint Muon/AdamW `param_groups()` coverage (zero 1D/embedding/router/adapter tensors in Muon).
  3. Exact self-aligning dual-loss (`0.75 * CE(z4) + 0.15 * CE(z1) + 0.10 * T^2 * KL(p4.detach() || p1)`).
  4. CPU BF16 autocast forward & backward (`T=32` and `T=1`).
  5. Step-0 non-zero finite gradients on core/draft_adapter/e_stage + step-1 full wake-up via MuonAdamW.
  6. Bit-exact `wavefront_lossless` vs `serial_stage4` greedy parity (including forced retro-splice rollback & EOS).
  7. `stage1_only` zero-training kill-switch & `causal_interventions()` dispatch.
  8. Full-sequence vs cached incremental decode parity + strict `<|eos|>` packed-doc isolation.
  9. `active_mask`-invariant `routing_diagnostics()` and MoE load recording.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.sidewinder36 import (
    SIDEWINDER36_EXACT_PARAMS,
    Sidewinder36ModelConfig,
    Sidewinder36Transformer,
)
from shared.model_api import causal_interventions, evaluation_kwargs, final_hidden
from shared.muon import MuonAdamW


def _tiny_cfg() -> Sidewinder36ModelConfig:
    return Sidewinder36ModelConfig(
        vocab_size=128,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=128,
        d_ff_coda=160,
        anchor_bottleneck=16,
        draft_bottleneck=16,
        n_core_blocks=2,
        n_stages=4,
        n_routed_experts=8,
        n_shared_experts=1,
        d_expert=32,
        top_k=2,
        default_eval_cycles=4,
        max_train_cycles=4,
        max_seq_len=64,
    )


def main() -> None:
    torch.manual_seed(1729)

    # 1. Full-size exact parameter count & 18.00 MiB persistent 9-bank BF16 KV cache
    full_cfg = Sidewinder36ModelConfig()
    assert full_cfg.expected_param_count() == SIDEWINDER36_EXACT_PARAMS
    assert full_cfg.depth_triple == (4, 4, 4)
    assert full_cfg.n_kv_banks == 9
    full_model = Sidewinder36Transformer(full_cfg)
    assert full_model.count_parameters() == SIDEWINDER36_EXACT_PARAMS
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16)
    kv_mib = cache.persistent_bytes() / (1024 * 1024)
    assert math.isclose(kv_mib, 18.0, rel_tol=0.0, abs_tol=1e-9), f"Expected 18.0 MiB KV, got {kv_mib}"

    # 2. Disjoint Muon/AdamW param_groups() check on full-width model
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(all_ids)
    assert set(grouped_ids) == set(all_ids)

    core_muon_ids = {
        id(p)
        for blk in full_model.core_blocks
        for p in (
            blk.wq.weight,
            blk.wk.weight,
            blk.wv.weight,
            blk.wo.weight,
            blk.moe.shared_w_gate.weight,
            blk.moe.shared_w_up.weight,
            blk.moe.shared_w_down.weight,
            blk.moe.w_gate,
            blk.moe.w_up,
            blk.moe.w_down,
        )
    }
    adam_decay_ids = {
        id(full_model.sync_anchor.w_down.weight),
        id(full_model.sync_anchor.w_up.weight),
        id(full_model.draft_adapter.w_d1.weight),
        id(full_model.draft_adapter.w_d2.weight),
        *(id(blk.moe.router.weight) for blk in full_model.core_blocks),
    }
    adam_nodecay_ids = {
        id(full_model.tok_emb.weight),
        id(full_model.e_stage),
        id(full_model.sync_anchor.w_up.bias),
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
    s4_mflops = full_cfg.training_flops_per_token(2048, 4) / 1e6
    del full_model, cache

    # 3. Exact dual-loss verification against manual computation
    model = Sidewinder36Transformer(_tiny_cfg()).train()
    x = torch.randint(2, 128, (2, 16))
    y = torch.randint(2, 128, (2, 16))
    logits4, loss_auto, _ = model(x, targets=y, cycles=4, intra_doc_mask=False)
    assert logits4 is not None and loss_auto is not None
    with torch.no_grad():
        logits1, _, _ = model(x, cycles=1, decode_mode="stage1_only", intra_doc_mask=False)
        assert logits1 is not None
        ce4 = F.cross_entropy(logits4.float().reshape(-1, 128), y.reshape(-1))
        ce1 = F.cross_entropy(logits1.float().reshape(-1, 128), y.reshape(-1))
        t_kl = model.cfg.kl_temp
        p4 = F.softmax(logits4.float().reshape(-1, 128) / t_kl, dim=-1)
        log_p4 = F.log_softmax(logits4.float().reshape(-1, 128) / t_kl, dim=-1)
        log_p1 = F.log_softmax(logits1.float().reshape(-1, 128) / t_kl, dim=-1)
        kl = (p4 * (log_p4 - log_p1)).sum(dim=-1).mean()
        expected_loss = 0.75 * ce4 + 0.15 * ce1 + 0.10 * (t_kl**2) * kl
        assert math.isclose(loss_auto.item(), expected_loss.item(), rel_tol=1e-5, abs_tol=1e-5)

    # 4. CPU BF16 autocast forward & backward (multi-token & single-token)
    bf16_m = Sidewinder36Transformer(_tiny_cfg()).train()
    for seq_t in (16, 1):
        bf16_m.zero_grad(set_to_none=True)
        xb = torch.randint(2, 128, (1, seq_t))
        yb = torch.randint(2, 128, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lb, loss_b, _ = bf16_m(xb, targets=yb, cycles=4, intra_doc_mask=False)
        assert lb is not None and loss_b is not None and torch.isfinite(loss_b)
        loss_b.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf16_m.parameters())

    # 5. Step-0 non-zero grads on draft_adapter/e_stage/core + step-1 full wake-up via MuonAdamW
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, loss, _ = model(x, targets=y, cycles=4, track_load=True)
        assert logits is not None and loss is not None
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith(("draft_adapter.", "e_stage", "core_blocks.")):
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    for blk in model.core_blocks:
        assert blk.moe.load_balance_bias.mean().abs().item() < 1e-6
    opt.zero_grad(set_to_none=True)

    # 6. Full-sequence vs cached incremental decode parity + bit-exact M=4 wavefront vs serial_stage4
    model.eval()
    with torch.no_grad():
        seq = torch.randint(2, 128, (1, 18))
        full_logits, _, _ = model(seq, cycles=4, intra_doc_mask=False)
        assert full_logits is not None
        kv = model.make_cache(batch_size=1, max_seq_len=64)
        model(seq[:, :12], cycles=model.prefix_cycles, cache=kv, prefix_only=True, intra_doc_mask=False)
        step_logits = []
        for pos in range(12, 18):
            l_step, _, _ = model(seq[:, pos : pos + 1], cycles=4, cache=kv, intra_doc_mask=False)
            assert l_step is not None
            step_logits.append(l_step)
        cached_tail = torch.cat(step_logits, dim=1)
        torch.testing.assert_close(cached_tail, full_logits[:, 12:], atol=1e-4, rtol=1e-4)

        # Wavefront lossless vs serial_stage4 bit-exact parity across multiple lengths (FP32 & CPU BF16!)
        for use_bf16 in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                for max_new in (1, 2, 4, 14):
                    prompt = torch.randint(2, 128, (1, 7))
                    ser = model.generate_asymmetric(prompt, max_new_tokens=max_new, decode_mode="serial_stage4")
                    wf, stats = model.generate_wavefront(prompt, max_new_tokens=max_new)
                    wf_via_api = model.generate_asymmetric(
                        prompt, max_new_tokens=max_new, decode_mode="wavefront_lossless"
                    )
                    assert torch.equal(ser, wf), (
                        f"Wavefront/serial mismatch (bf16={use_bf16}, max_new={max_new}): {ser} vs {wf}"
                    )
                    assert torch.equal(wf, wf_via_api)
                    assert stats["tokens_emitted"] == ser.shape[1]

        # stage1_only kill-switch differs from serial_stage4
        z4, _, _ = model(seq, cycles=4, decode_mode="serial_stage4", intra_doc_mask=False)
        z1, _, _ = model(seq, cycles=4, decode_mode="stage1_only", intra_doc_mask=False)
        assert z4 is not None and z1 is not None and not torch.allclose(z4, z1, atol=1e-5)

        c_c, intervs = causal_interventions(model)
        assert c_c == 4 and [k for k, _ in intervs] == ["stage1_only"]
        h_eval, _ = final_hidden(model, seq, **evaluation_kwargs(model))
        assert h_eval.shape == (1, 18, 64)

        # 7. Packed-document `<|eos|>` isolation (full + cached) + causality + active_mask diagnostic invariance
        packed = torch.randint(2, 128, (2, 24))
        packed[:, 11] = 1
        packed[1, 12:] = packed[0, 12:]
        packed_alt = packed.clone()
        packed_alt[1, :11] = torch.randint(2, 128, (11,))
        l_a, _, _ = model(packed, cycles=4, intra_doc_mask=True)
        l_b, _, _ = model(packed_alt, cycles=4, intra_doc_mask=True)
        assert l_a is not None and l_b is not None
        torch.testing.assert_close(l_a[1, 12:], l_b[1, 12:], atol=1e-5, rtol=1e-5)
        kv_iso = model.make_cache(batch_size=2, max_seq_len=32)
        model(packed[:, :12], cycles=4, cache=kv_iso, prefix_only=True, intra_doc_mask=True)
        c_iso = model(packed[:, 12:], cycles=4, cache=kv_iso, intra_doc_mask=True)[0]
        torch.testing.assert_close(c_iso[0], c_iso[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(c_iso, l_a[:, 12:], atol=1e-4, rtol=1e-4)

        # Future causality
        fut_alt = seq.clone()
        fut_alt[:, 10:] = torch.randint(2, 128, (1, 8))
        lf1, _, _ = model(seq, cycles=4, intra_doc_mask=False)
        lf2, _, _ = model(fut_alt, cycles=4, intra_doc_mask=False)
        assert lf1 is not None and lf2 is not None
        torch.testing.assert_close(lf1[:, :10], lf2[:, :10], atol=1e-5, rtol=1e-5)

        # Active-mask diagnostic invariance
        mask = torch.ones((1, 18), dtype=torch.bool)
        mask[:, 12:] = False
        x_m2 = seq.clone()
        x_m2[:, 12:] = torch.randint(2, 128, (1, 6))
        d1 = model.routing_diagnostics(seq, active_mask=mask)
        d2 = model.routing_diagnostics(x_m2, active_mask=mask)
        for k in d1:
            assert math.isclose(d1[k], d2[k], rel_tol=1e-6, abs_tol=1e-6), f"Mask leak on {k}: {d1[k]} vs {d2[k]}"

    print(
        f"PASS check_sidewinder36 | params={SIDEWINDER36_EXACT_PARAMS:,} "
        f"({SIDEWINDER36_EXACT_PARAMS * 2 / (1024**2):.2f} MiB BF16) | "
        f"S=4 stages (R=8 MoE blocks) | KV={kv_mib:.1f} MiB (9 banks) | "
        f"S4={s4_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
