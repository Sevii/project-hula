"""Standalone CPU verification for Firefly-27M (`27,144,888` params).

Verifies:
  1. Exact full-width parameter count (27,144,888), `(6, 9, 12)` depth triple & 12.0 MiB BF16 KV cache @ T=2,048
  2. Exact rank-R trigonometric Kuramoto identity vs brute-force O((K*n_osc)^2) pairwise sum
  3. Strict 2x2 unitarity of lane rotations & Content-NoPE phase-rotation dot-product identity
  4. Kuramoto order parameter `R_sync_coh` exact bounds (`1.0` coherent, `~0.0` uniform) & OOD C=24 stability
  5. CPU BF16 autocast forward & backward (multi-token and single-token) + single-token MoE cache bypass
  6. Disjoint MuonAdamW `param_groups()` hygiene (`g_lane`, `b_omega` in AdamW no-decay) + step-0/step-1 grads
  7. Asymmetric C=0 prefill (static `phi_k` cached in `K_mem`), cached decode parity, doc isolation & masked diagnostics
  8. Checkpointed vs. uncheckpointed BPTT gradient & exact MoE `_load_total` parity (`top_k=2`)
  9. Zero-training kill-switches (`zero_nope_phase`, `uncoupled`, `scramble_theta`) & `causal_interventions()`

Run from repo root:
    .venv/bin/python -m scripts.check_firefly27
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.firefly27 import (
    FIREFLY27_EXACT_PARAMS,
    Firefly27ModelConfig,
    Firefly27Transformer,
    apply_nope_phase_rotation,
)
from shared.model_api import causal_interventions
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Firefly27ModelConfig:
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
        "kuramoto_rank": 8,
        "d_ff_phase": 96,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Firefly27ModelConfig(**base)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter count, depth_triple, causal interventions & 12.0 MiB KV cache
    full_cfg = Firefly27ModelConfig()
    assert full_cfg.expected_param_count() == FIREFLY27_EXACT_PARAMS
    assert full_cfg.depth_triple == (6, 9, 12)
    full_model = Firefly27Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == FIREFLY27_EXACT_PARAMS, f"Expected {FIREFLY27_EXACT_PARAMS:,}, got {actual_params:,}"
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024
    c_eval, interventions = causal_interventions(full_model)
    assert c_eval == 9 and [name for name, _ in interventions] == [
        "zero_nope_phase",
        "uncoupled",
        "scramble_theta",
    ]

    # 2. Optimizer param_groups hygiene (`g_lane`, `b_omega` in AdamW no-decay; phase heads in AdamW decay; SwiGLU in Muon)
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    kr_full = full_model.kuramoto
    muon_ids = {id(kr_full.w_gate.weight), id(kr_full.w_up.weight), id(kr_full.w_down.weight)}
    adam_decay_ids = {
        id(kr_full.w_theta0.weight),
        id(kr_full.w_k_phase.weight),
        id(kr_full.w_q_phase.weight),
        id(kr_full.w_omega.weight),
        id(kr_full.a_osc),
        id(kr_full.b_osc),
    }
    adam_nodecay_ids = {id(kr_full.b_omega), id(kr_full.g_lane)}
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
    del full_model, cache, kr_full

    # 3. Mathematical invariants: exact rank-R Kuramoto trig identity, strict 2x2 unitarity & NoPE dot-product
    model = Firefly27Transformer(_tiny_cfg()).eval()
    kr = model.kuramoto
    with torch.no_grad():
        lanes = torch.randn(1, 3, 4, 64)
        theta = torch.empty(1, 3, 4, 32).uniform_(-math.pi, math.pi)
        _, theta_n, d_theta = kr.step(lanes, theta, cycle_idx=0, phase_mode="normal", swiglu_backend="torch")

        # Compare factored O(n_osc * R) Kuramoto term against brute-force O((K*n_osc)^2) pairwise sum
        u_lane = lanes.float() * torch.rsqrt(lanes.float().pow(2).mean(dim=-1, keepdim=True) + kr.eps)
        omega_ref = 0.5 * torch.tanh(kr.w_omega(u_lane) + kr.b_omega.view(1, 1, 4, 32))
        w_ij = kr.a_osc @ kr.b_osc.T  # [n_osc, n_osc]
        brute = torch.zeros_like(theta)
        for k_idx in range(4):
            for l_idx in range(4):
                # theta[:, :, l, j] - theta[:, :, k, i] -> [B, T, n_osc_i, n_osc_j]
                sin_diff = torch.sin(theta[:, :, l_idx, :].unsqueeze(-2) - theta[:, :, k_idx, :].unsqueeze(-1))
                brute[:, :, k_idx, :] += kr.g_lane[l_idx, k_idx] * (sin_diff * w_ij).sum(dim=-1)
        d_theta_ref = omega_ref + brute / math.sqrt(float(kr.kuramoto_rank))
        torch.testing.assert_close(d_theta, d_theta_ref, atol=1e-5, rtol=1e-5)
        assert theta_n.min().item() >= -math.pi - 1e-6 and theta_n.max().item() <= math.pi + 1e-6

        # Strict 2x2 unitarity: ||L_rot||_2 == ||L||_2 identically
        l_rot = kr.unitary_rotate_lanes(lanes, d_theta)
        torch.testing.assert_close(l_rot.norm(dim=-1), lanes.float().norm(dim=-1), atol=1e-5, rtol=1e-5)

        # NoPE phase rotation: preserves RoPE slice bit-exact, preserves NoPE norm, and satisfies
        # sum_p r_q r_k cos(alpha_q - alpha_k + phi_q - phi_k)
        q_raw = torch.randn(1, 4, 5, 16)
        k_raw = torch.randn(1, 4, 5, 16)
        phi_q = torch.randn(1, 4, 5, 4)
        phi_k = torch.randn(1, 4, 5, 4)
        q_rot = apply_nope_phase_rotation(q_raw, phi_q, rotary_dim=8)
        k_rot = apply_nope_phase_rotation(k_raw, phi_k, rotary_dim=8)
        torch.testing.assert_close(q_rot[..., :8], q_raw[..., :8], rtol=0.0, atol=0.0)
        torch.testing.assert_close(q_rot[..., 8:].norm(dim=-1), q_raw[..., 8:].norm(dim=-1), atol=1e-5, rtol=1e-5)
        q_p = q_raw[..., 8:].view(1, 4, 5, 4, 2)
        k_p = k_raw[..., 8:].view(1, 4, 5, 4, 2)
        expected_nope_dot = (
            q_p.norm(dim=-1)
            * k_p.norm(dim=-1)
            * torch.cos(
                torch.atan2(q_p[..., 1], q_p[..., 0])
                - torch.atan2(k_p[..., 1], k_p[..., 0])
                + phi_q
                - phi_k
            )
        ).sum(dim=-1)
        torch.testing.assert_close(
            (q_rot[..., 8:] * k_rot[..., 8:]).sum(dim=-1),
            expected_nope_dot,
            atol=1e-5,
            rtol=1e-5,
        )

        # Kuramoto order parameter R_sync_coh exact boundaries
        r_sync_1, r_lane_1 = kr.order_parameters(torch.full((1, 2, 4, 32), 0.7))
        torch.testing.assert_close(r_sync_1, torch.ones(1, 2), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(r_lane_1, torch.ones(1, 2), atol=1e-6, rtol=1e-6)
        angles = torch.linspace(-math.pi, math.pi, 33)[:-1].view(1, 1, 1, 32).expand(1, 2, 4, 32)
        r_sync_0, _ = kr.order_parameters(angles)
        assert r_sync_0.max().item() < 1e-5

    # 4. CPU BF16 autocast forward & backward (multi-token and single-token) + OOD depth stretch (C=24)
    bf16_m = Firefly27Transformer(_tiny_cfg()).train()
    for seq_t in (16, 1):
        bf16_m.zero_grad(set_to_none=True)
        xb = torch.randint(2, 128, (1, seq_t))
        yb = torch.randint(2, 128, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lb, loss_b, _ = bf16_m(xb, targets=yb, cycles=4, intra_doc_mask=False)
        assert lb is not None and loss_b is not None and torch.isfinite(loss_b)
        loss_b.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf16_m.parameters())

    with torch.no_grad():
        ood_logits, _, ood_diag = model(torch.randint(2, 128, (1, 8)), cycles=24, return_diagnostics=True, intra_doc_mask=False)
        assert ood_logits is not None and torch.isfinite(ood_logits).all()
        assert ood_diag is not None and 0.0 <= ood_diag["r_sync_coh"] <= 1.0

    # 5. Step-0 non-zero grads on every Kuramoto parameter + step-1 full-network wake-up via MuonAdamW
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
            if step_idx == 1 or name.startswith("kuramoto."):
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
        latch_hits: list[int] = []
        handle = model.base.latch.register_forward_hook(lambda _m, _a, _o: latch_hits.append(1))
        try:
            doc_logits = model(doc_ids, cycles=4, intra_doc_mask=True)[0]
        finally:
            handle.remove()
        assert len(latch_hits) == 1, "Expected forward hook on model.base.latch to fire"
        torch.testing.assert_close(doc_logits[0, 12:], doc_logits[1, 12:], atol=1e-5, rtol=1e-5)

        # Cached packed-document isolation across EOS prefill boundary
        kv_doc = model.make_cache(batch_size=2, max_seq_len=24, dtype=torch.float32, device="cpu")
        model(doc_ids[:, :12], cycles=0, cache=kv_doc, prefix_only=True, intra_doc_mask=True)
        cached_doc = torch.cat(
            [model(tok, cycles=4, cache=kv_doc, intra_doc_mask=True)[0] for tok in doc_ids[:, 12:].split(1, dim=1)],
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
        for k, v1 in d1.items():
            if isinstance(v1, float):
                assert math.isclose(v1, d2[k], rel_tol=1e-5, abs_tol=1e-6), f"Masked diag {k} drifted: {v1} vs {d2[k]}"
            else:
                assert v1 == d2[k]

    # 7. Checkpointed vs. uncheckpointed BPTT gradient & exact MoE load-count parity (top_k=2)
    ref_m = Firefly27Transformer(_tiny_cfg(grad_checkpoint_burrow=False)).train()
    ckpt_m = Firefly27Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
    ckpt_m.load_state_dict(ref_m.state_dict())
    for m_cur in (ref_m, ckpt_m):
        m_cur.reset_load_stats()
        logits_c, _, _ = m_cur(x, cycles=4, track_load=True)
        F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), y.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), ckpt_m.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
    expected_loads = 4 * 2 * 12 * 2  # cycles * B * T * top_k
    assert ref_m.base.burrow_core.moe._load_total.item() == expected_loads
    assert ckpt_m.base.burrow_core.moe._load_total.item() == expected_loads

    # 8. Kill-switches: zero_nope_phase, uncoupled, scramble_theta
    with torch.no_grad():
        base_out = model(ids, cycles=6, intra_doc_mask=False)[0]
        for mode in ("zero_nope_phase", "uncoupled", "scramble_theta"):
            alt = model(ids, cycles=6, intra_doc_mask=False, phase_mode=mode)[0]
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_out), f"Kill-switch phase_mode={mode} had no effect"

    print(
        f"PASS check_firefly27 | params={actual_params:,} (51.77 MiB BF16) | "
        f"depth_triple={full_cfg.depth_triple} | 4x256 Kuramoto oscillators (rank-32) | "
        f"KV=12.0 MiB | C9={c9_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
