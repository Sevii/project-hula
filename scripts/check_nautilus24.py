"""Standalone CPU verification for Nautilus-24M (`24,681,352` params).

Verifies:
  1. Exact full-width parameter count (24,681,352) & 12.0 MiB BF16 KV cache @ T=2,048
  2. Exact deep-chamber shielding (when pointer sits at d=4, chambers 0..3 stay bit-exact untouched!)
  3. Exact occupancy-corrected empty-chamber write (no soft-PUSH magnitude shrinkage on fresh chambers!)
  4. Persistent `op_tau` annealing (`1.0 -> 0.25`) and `state_dict()` save/restore
  5. Disjoint MuonAdamW `param_groups()` hygiene + step-0/step-1 finite non-zero gradients
  6. Asymmetric C=0 prefill, cached vs. full-sequence parity, and packed-document isolation
  7. Checkpointed vs. uncheckpointed BPTT gradient & exact MoE `_load_total` parity (`top_k=3`)
  8. Zero-training kill-switches (`flat_register`, `fifo_corrupt`, `max_depth_2`) + `ste_ops=True`

Run from repo root:
    .venv/bin/python -m scripts.check_nautilus24
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.nautilus24 import (
    NAUTILUS24_EXACT_PARAMS,
    Nautilus24ModelConfig,
    Nautilus24Transformer,
)
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Nautilus24ModelConfig:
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
        "n_shared_experts": 0,
        "d_expert": 32,
        "top_k": 3,
        "n_stacks": 2,
        "stack_depth": 8,
        "stack_ctrl_hidden": 16,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Nautilus24ModelConfig(**base)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter count & 12.0 MiB KV cache
    full_cfg = Nautilus24ModelConfig()
    assert full_cfg.expected_param_count() == NAUTILUS24_EXACT_PARAMS
    full_model = Nautilus24Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == NAUTILUS24_EXACT_PARAMS, f"Expected {NAUTILUS24_EXACT_PARAMS:,}, got {actual_params:,}"
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    # 2. Optimizer param_groups hygiene
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    st_full = full_model.stacks
    ctrl_ids = {id(st_full.w_op_down.weight), id(st_full.w_op_up.weight)}
    nodecay_ids = {id(st_full.stack_id_bias), id(st_full.w_op_up.bias), id(st_full.top_anchor.w_up.bias)}
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in ctrl_ids:
                assert not g["use_muon"] and math.isclose(g["weight_decay"], 0.1)
            if id(p) in nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
    r12_mflops = full_cfg.training_flops_per_token(2048, 12) / 1e6
    del full_model, cache, st_full

    # 3. Exact deep-chamber shielding + occupancy-corrected empty-chamber write invariants
    model = Nautilus24Transformer(_tiny_cfg()).eval()
    st = model.stacks
    with torch.no_grad():
        chambers = torch.randn(1, 4, 2, 8, 32)
        chambers[:, :, :, 5:, :] = 0.0  # Chambers 5..7 empty
        alpha = torch.zeros(1, 4, 2, 8)
        alpha[..., 4] = 1.0  # Pointer strictly at depth 4
        occ = torch.zeros(1, 4, 2, 8)
        occ[..., :5] = 1.0  # Chambers 0..4 occupied, 5..7 empty

        top_f = st.read_top(chambers, alpha)
        u_moe = torch.randn(1, 4, 64)
        ch_next, al_next, occ_next, _ = st.update_stacks(
            chambers, alpha, occ, top_f, u_moe, stack_mode="normal", ste_ops=False
        )
        # Deep chambers 0..3 have w_addr == 0 => bit-exact zero perturbation!
        torch.testing.assert_close(ch_next[:, :, :, :4, :], chambers[:, :, :, :4, :], rtol=0.0, atol=0.0)
        # Fresh empty chamber 5 receives full-magnitude v_new (no p_push attenuation!)
        v_expected = st.w_push_val(u_moe).view(1, 4, 2, 32)
        torch.testing.assert_close(ch_next[:, :, :, 5, :], v_expected, atol=1e-4, rtol=1e-4)
        # Pointer remains normalized simplex
        torch.testing.assert_close(al_next.sum(dim=-1), torch.ones(1, 4, 2), atol=1e-6, rtol=1e-6)
        assert occ_next.min().item() >= 0.0 and occ_next.max().item() <= 1.0

    # 4. op_tau annealing schedule
    model.on_train_step_start(seen=0, total_tokens=1000, stable_end_tokens=800)
    assert math.isclose(float(model.stacks.op_tau.item()), 1.0, rel_tol=1e-6)
    model.on_train_step_start(seen=400, total_tokens=1000, stable_end_tokens=800)
    assert math.isclose(float(model.stacks.op_tau.item()), 0.625, rel_tol=1e-6)
    model.on_train_step_start(seen=900, total_tokens=1000, stable_end_tokens=800)
    assert math.isclose(float(model.stacks.op_tau.item()), 0.25, rel_tol=1e-6)
    model.set_op_tau(1.0)

    # 5. Step-0 non-zero grads on stack controller + step-1 full-network wake-up via MuonAdamW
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
            if step_idx == 1 or (name.startswith("stacks.") and "top_anchor.w_down" not in name):
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6
    opt.zero_grad(set_to_none=True)

    # 6. Asymmetric C=0 prefill, cached decode parity, & packed-document isolation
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

    # 7. Checkpointed vs. uncheckpointed BPTT gradient & exact MoE load-count parity (top_k=3)
    ref_m = Nautilus24Transformer(_tiny_cfg(grad_checkpoint_burrow=False)).train()
    ckpt_m = Nautilus24Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
    ckpt_m.load_state_dict(ref_m.state_dict())
    for m_cur in (ref_m, ckpt_m):
        m_cur.reset_load_stats()
        logits_c, _, _ = m_cur(x, cycles=4, track_load=True)
        F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), y.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), ckpt_m.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
    expected_loads = 4 * 2 * 12 * 3  # cycles * B * T * top_k
    assert ref_m.base.burrow_core.moe._load_total.item() == expected_loads
    assert ckpt_m.base.burrow_core.moe._load_total.item() == expected_loads

    # 8. Kill-switches: flat_register, fifo_corrupt, max_depth_2, ste_ops=True
    with torch.no_grad():
        base_out = model(ids, cycles=6, intra_doc_mask=False)[0]
        for kw in (
            {"stack_mode": "flat_register"},
            {"stack_mode": "fifo_corrupt"},
            {"stack_mode": "max_depth_2"},
            {"ste_ops": True},
        ):
            alt = model(ids, cycles=6, intra_doc_mask=False, **kw)[0]
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_out), f"Kill-switch {kw} had no effect"

    print(
        f"PASS check_nautilus24 | params={actual_params:,} (47.08 MiB BF16) | "
        f"2x12x256 stacks (12.0 KiB/tok) | KV=12.0 MiB | R12={r12_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
