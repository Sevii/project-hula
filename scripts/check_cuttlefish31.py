"""Standalone CPU verification for Cuttlefish-31M (`31,230,772` params).

Verifies:
  1. Exact full-width parameter count (31,230,772), `(6, 9, 12)` depth triple, 2 untied Sync blocks/anchors & 12.0 MiB KV cache
  2. FP32 fast-weight state footprint (`64.0 KiB`/token for `4 x 64x64`, preserved under BF16 autocast)
  3. Exact two-sided damped Householder identity & strict `||M||_op <= 1.0` contraction over 30 cycles (FP32 & BF16 autocast)
  4. CPU BF16 autocast forward & backward (multi-token and single-token)
  5. Disjoint MuonAdamW `param_groups()` hygiene + step-0 non-zero grads on ALL `fast_op` params (incl. `(u,v)` compiler rows)
  6. Asymmetric C=0 prefill, cached decode parity, packed-document isolation & `active_mask`-invariant diagnostics
  7. Gear-B-only & full-cycle gradient checkpointing BPTT parity + exact MoE `_load_total` parity (`top_k=2`)
  8. Zero-training kill-switches (`diagonal`, `freeze_c1`, `no_square`) & `causal_interventions()`

Run from repo root:
    .venv/bin/python -m scripts.check_cuttlefish31
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.cuttlefish31 import (
    CUTTLEFISH31_EXACT_PARAMS,
    Cuttlefish31ModelConfig,
    Cuttlefish31Transformer,
)
from shared.model_api import causal_interventions
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Cuttlefish31ModelConfig:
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
        "n_op_groups": 4,
        "op_dim": 8,
        "op_rank": 2,
        "op_comp_hidden": 32,
        "d_ff_op": 128,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Cuttlefish31ModelConfig(**base)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter count, depth_triple, 2x untied Sync/Anchor, causal interventions & 12 MiB KV
    full_cfg = Cuttlefish31ModelConfig()
    assert full_cfg.expected_param_count() == CUTTLEFISH31_EXACT_PARAMS
    assert full_cfg.depth_triple == (6, 9, 12)
    full_model = Cuttlefish31Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == CUTTLEFISH31_EXACT_PARAMS, f"Expected {CUTTLEFISH31_EXACT_PARAMS:,}, got {actual_params:,}"
    assert len(full_model.base.sync_core) == 2 and len(full_model.base.sync_anchor) == 2
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024
    c_eval, interventions = causal_interventions(full_model)
    assert c_eval == 9 and [name for name, _ in interventions] == ["diagonal", "freeze_c1", "no_square"]

    # Check FP32 fast-weight state footprint (`4 x 64 x 64 x 4B = 64.0 KiB`/token, retained under BF16 autocast)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        m_fp32 = full_model.fast_op.init_operators(torch.randn(1, 4, full_cfg.d_model))
        assert m_fp32.dtype == torch.float32
        assert m_fp32.numel() * m_fp32.element_size() // 4 == 64 * 1024

    # 2. Optimizer param_groups hygiene
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    fo_full = full_model.fast_op
    muon_ids = {
        id(fo_full.w_sub_in.weight),
        id(fo_full.w_sub_out.weight),
        id(fo_full.w_gate.weight),
        id(fo_full.w_up.weight),
        id(fo_full.w_down.weight),
    }
    adam_decay_ids = {
        id(fo_full.w_comp_down.weight),
        id(fo_full.w_comp_up.weight),
        id(fo_full.w_lane_write.weight),
    }
    adam_nodecay_ids = {
        id(fo_full.op_in_norm.weight),
        id(fo_full.w_comp_up.bias),
        id(fo_full.w_lane_write.bias),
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
    del full_model, cache, fo_full

    # 3. Exact damped Householder identity & strict ||M||_op <= 1.0 contraction over 30 cycles
    model = Cuttlefish31Transformer(_tiny_cfg()).eval()
    fo = model.fast_op
    with torch.no_grad():
        m_mat = fo.init_operators(torch.randn(1, 2, 64))
        eye = torch.eye(fo.op_dim).view(1, 1, 1, fo.op_dim, fo.op_dim)
        for step_i in range(30):
            u = F.normalize(torch.randn(1, 2, 4, fo.op_dim), dim=-1)
            v = F.normalize(torch.randn(1, 2, 4, fo.op_dim), dim=-1)
            beta = torch.rand(1, 2, 4, 1) if step_i < 25 else torch.full((1, 2, 4, 1), 1.0 if step_i % 2 == 0 else 0.5)
            m_fast = fo.damped_householder_update(m_mat, u, v, beta)
            h_u = eye - (2.0 * beta).unsqueeze(-1) * torch.einsum("btgi,btgj->btgij", u, u)
            h_v = eye - (2.0 * beta).unsqueeze(-1) * torch.einsum("btgi,btgj->btgij", v, v)
            m_ref = h_u @ m_mat @ h_v
            torch.testing.assert_close(m_fast, m_ref, atol=1e-5, rtol=1e-5)
            m_mat = m_fast
            assert torch.linalg.matrix_norm(m_mat, ord=2).max().item() <= 1.0 + 1e-5

    # 4. CPU BF16 autocast forward & backward (multi-token and single-token) + spectral norm guarantee
    bf16_m = Cuttlefish31Transformer(_tiny_cfg()).train()
    for seq_t in (16, 1):
        bf16_m.zero_grad(set_to_none=True)
        xb = torch.randint(2, 128, (1, seq_t))
        yb = torch.randint(2, 128, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lb, loss_b, _ = bf16_m(xb, targets=yb, cycles=4, intra_doc_mask=False)
        assert lb is not None and loss_b is not None and torch.isfinite(loss_b)
        loss_b.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf16_m.parameters())
    bf16_m.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _, _, bf16_diag = bf16_m(
            torch.randint(2, 128, (1, 16)), cycles=12, intra_doc_mask=False, return_diagnostics=True
        )
        assert bf16_diag is not None and bf16_diag["op_spec_norm_max"] <= 1.0 + 1e-5

    # 5. Step-0 non-zero grads on every fast_op parameter + step-1 full-network wake-up via MuonAdamW
    model.train()
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    x = torch.randint(2, 128, (2, 12))
    y = torch.randint(2, 128, (2, 12))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        logits, _, _ = model(x, cycles=4, track_load=True)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith("fast_op."):
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6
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

        # Cached packed-document isolation across EOS boundary
        kv_doc = model.make_cache(batch_size=2, max_seq_len=24, dtype=torch.float32, device="cpu")
        model(doc_ids[:, :12], cycles=0, cache=kv_doc, prefix_only=True, intra_doc_mask=True)
        cached_doc = torch.cat(
            [model(doc_ids[:, pos : pos + 1], cycles=4, cache=kv_doc, intra_doc_mask=True)[0] for pos in range(12, 24)],
            dim=1,
        )
        torch.testing.assert_close(cached_doc[0], cached_doc[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cached_doc, doc_logits[:, 12:], atol=1e-5, rtol=1e-5)

        mask = torch.zeros(1, 16, dtype=torch.bool)
        mask[:, :8] = True
        ids_alt = ids.clone()
        ids_alt[:, 8:] = torch.randint(2, 128, (1, 8))
        l1, _, d1 = model(ids, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
        l2, _, d2 = model(ids_alt, cycles=4, active_mask=mask, return_diagnostics=True, intra_doc_mask=False)
        torch.testing.assert_close(l1[:, :8], l2[:, :8], atol=1e-5, rtol=1e-5)
        assert d1["op_spec_norm_max"] <= 1.0 + 1e-5
        for k, v1 in d1.items():
            if isinstance(v1, float):
                assert math.isclose(v1, d2[k], rel_tol=1e-5, abs_tol=1e-6), f"Masked diag {k} drifted: {v1} vs {d2[k]}"
            else:
                assert v1 == d2[k]

    # 7. Gear-B-only & full-cycle checkpointing BPTT gradient & exact MoE load-count parity (top_k=2)
    ref_m = Cuttlefish31Transformer(_tiny_cfg(grad_checkpoint_burrow=False, checkpoint_gear_b=False)).train()
    gb_m = Cuttlefish31Transformer(_tiny_cfg(grad_checkpoint_burrow=False, checkpoint_gear_b=True)).train()
    full_c = Cuttlefish31Transformer(_tiny_cfg(grad_checkpoint_burrow=True, checkpoint_gear_b=True)).train()
    gb_m.load_state_dict(ref_m.state_dict())
    full_c.load_state_dict(ref_m.state_dict())
    for m_cur in (ref_m, gb_m, full_c):
        m_cur.reset_load_stats()
        logits_c, _, _ = m_cur(x, cycles=4, track_load=True)
        F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), y.reshape(-1)).backward()
    for (n1, p1), (_, p2), (_, p3) in zip(
        ref_m.named_parameters(), gb_m.named_parameters(), full_c.named_parameters(), strict=True
    ):
        assert p1.grad is not None and p2.grad is not None and p3.grad is not None, f"Missing grad {n1}"
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(p1.grad, p3.grad, atol=1e-5, rtol=1e-4)
    expected_loads = 4 * 2 * 12 * 2
    assert ref_m.base.burrow_core.moe._load_total.item() == expected_loads
    assert gb_m.base.burrow_core.moe._load_total.item() == expected_loads
    assert full_c.base.burrow_core.moe._load_total.item() == expected_loads

    # 8. Kill-switches: diagonal (purely diagonal recurrent state), freeze_c1, no_square
    with torch.no_grad():
        base_out = model(ids, cycles=6, intra_doc_mask=False)[0]
        for mode in ("diagonal", "freeze_c1", "no_square"):
            alt, _, alt_diag = model(ids, cycles=6, intra_doc_mask=False, op_mode=mode, return_diagnostics=True)
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_out), f"Kill-switch op_mode={mode} had no effect"
            assert alt_diag is not None and alt_diag["op_spec_norm_max"] <= 1.0 + 1e-5
            if mode == "diagonal":
                assert alt_diag["op_offdiag_energy_frac"] == 0.0

    print(
        f"PASS check_cuttlefish31 | params={actual_params:,} (59.57 MiB BF16) | "
        f"depth_triple={full_cfg.depth_triple} | 4x64x64 Householder ops (64.0 KiB FP32/tok) | "
        f"KV=12.0 MiB | C9={c9_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
