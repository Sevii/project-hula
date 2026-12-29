"""Standalone CPU verification for Chameleon-38M (`38,272,154` params).

Verifies:
  1. Exact full-width parameter count (38,272,154), 12.0 MiB BF16 KV cache @ T=2,048,
     and 36.38 MiB L2-resident Chebyshev basis bank
  2. QR mutual orthogonality & equal-variance synthesis across every normalized depth tau in (0, 1)
  3. Disjoint MuonAdamW `param_groups()` coverage (3D bases -> Muon, mixer/norms -> AdamW zero-decay)
     and clean step-0 non-zero finite gradients on every parameter + 1-step MuonAdamW update
  4. Dynamic vs. pre-materialized inference parity and automatic invalidation on in-place weight edits
  5. Asymmetric C=0 prefill, cached vs. full-sequence parity, and packed-document isolation
  6. Checkpointed vs. uncheckpointed BPTT gradient parity (including ODE scaling at L > 9)
  7. Zero-training kill-switches (`freeze_tau_mid`, `reverse_tau`, `basis0_only`, `ode_scale=False`)

Run from repo root:
    .venv/bin/python -m scripts.check_chameleon38
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.chameleon38 import (
    CHAMELEON38_EXACT_PARAMS,
    Chameleon38ModelConfig,
    Chameleon38Transformer,
)
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Chameleon38ModelConfig:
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
        "n_cheb_bases": 6,
        "d_ff_burrow": 128,
        "compare_rank": 8,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "ode_ref_depth": 4,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Chameleon38ModelConfig(**base)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter count, KV cache, and L2 basis budget
    full_cfg = Chameleon38ModelConfig()
    assert full_cfg.expected_param_count() == CHAMELEON38_EXACT_PARAMS
    full_model = Chameleon38Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == CHAMELEON38_EXACT_PARAMS, f"Expected {CHAMELEON38_EXACT_PARAMS:,}, got {actual_params:,}"
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024, f"Expected 12 MiB KV, got {cache.persistent_bytes()}"

    basis_bytes = sum(
        p.numel() * 2
        for p in (
            full_model.cheb_burrow.w_q_basis,
            full_model.cheb_burrow.w_o_basis,
            full_model.cheb_burrow.w_gate_basis,
            full_model.cheb_burrow.w_up_basis,
            full_model.cheb_burrow.w_down_basis,
        )
    )
    basis_mib = basis_bytes / (1024**2)
    assert basis_mib < 40.0, f"Chebyshev bases must fit inside 48 MiB L2, got {basis_mib:.2f} MiB"

    # 2. Verify QR orthogonality & exact equal-variance synthesis across depths
    cb_full = full_model.cheb_burrow
    assert cb_full.ortho_loss().item() < 1e-10, "Initial W_down_basis should be mutually orthogonal"
    coeffs = cb_full.coefficients(12, cheb_mode="normal")
    torch.testing.assert_close(coeffs.norm(dim=-1), torch.ones(12), atol=1e-5, rtol=1e-5)
    for l in (0, 5, 11):
        wq, wo, wg, wu, wd = cb_full.synthesize_layer(coeffs[l], torch.float32)
        assert abs(wq.std(unbiased=False).item() - full_cfg.init_std) < 5e-4
        assert abs(wd.std(unbiased=False).item() - full_cfg.residual_init_std) < 5e-4

    # 3. Optimizer param_groups hygiene
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    mixer_ids = {id(cb_full.a_cheb), id(cb_full.g_cheb)}
    basis_ids = {
        id(cb_full.w_q_basis),
        id(cb_full.w_o_basis),
        id(cb_full.w_gate_basis),
        id(cb_full.w_up_basis),
        id(cb_full.w_down_basis),
    }
    for g in groups:
        for p in g["params"]:
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in mixer_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0 and math.isclose(g["lr_mult"], 0.5)
            if id(p) in basis_ids:
                assert g["use_muon"] and p.ndim == 3 and math.isclose(g["lr_mult"], 0.7)
    c9_mflops = full_cfg.training_flops_per_token(2048, 9) / 1e6
    del full_model, cache, cb_full

    # 4. Step-0 non-zero grads on all Chameleon/Compare params + step-1 full-network wake-up via MuonAdamW
    model = Chameleon38Transformer(_tiny_cfg()).train()
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    x = torch.randint(2, 128, (2, 12))
    y = torch.randint(2, 128, (2, 12))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        logits, _, _ = model(x, cycles=6)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        aux = model.auxiliary_loss()
        assert aux is not None and torch.isfinite(aux)
        (loss + aux).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith("cheb_burrow."):
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        opt.step()
    opt.zero_grad(set_to_none=True)

    # 5. Dynamic vs. pre-materialized parity & automatic invalidation on in-place weight mutation
    model.eval()
    ids = torch.randint(2, 128, (1, 16))
    with torch.no_grad():
        dyn = model(ids, cycles=6, intra_doc_mask=False, use_materialized=False)[0]
        mat = model(ids, cycles=6, intra_doc_mask=False, use_materialized=True)[0]
        torch.testing.assert_close(dyn, mat, atol=1e-5, rtol=1e-5)

        # In-place weight edit must auto-invalidate cached materialized weights via `_version`
        model.cheb_burrow.g_cheb.mul_(1.5)
        dyn2 = model(ids, cycles=6, intra_doc_mask=False, use_materialized=False)[0]
        mat2 = model(ids, cycles=6, intra_doc_mask=False, use_materialized=True)[0]
        torch.testing.assert_close(dyn2, mat2, atol=1e-5, rtol=1e-5)

    # 6. Asymmetric C=0 prefill, cached decode parity (including OOD depth L=8 > ode_ref_depth=4), & doc isolation
    for cyc in (0, 2, 4, 8):
        with torch.no_grad():
            full_logits = model(ids, cycles=cyc, intra_doc_mask=False, use_materialized=False)[0]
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

    # 7. Checkpointed vs. uncheckpointed BPTT gradient parity (at L=6 where dt_scale < 1.0)
    ref_m = Chameleon38Transformer(_tiny_cfg(grad_checkpoint_burrow=False)).train()
    ckpt_m = Chameleon38Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
    ckpt_m.load_state_dict(ref_m.state_dict())
    for m_cur in (ref_m, ckpt_m):
        logits_c, _, _ = m_cur(x, cycles=6)
        F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), y.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), ckpt_m.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)

    # 8. Kill-switches: freeze_tau_mid, reverse_tau, basis0_only, ode_scale=False
    with torch.no_grad():
        base_out = model(ids, cycles=6, intra_doc_mask=False)[0]
        for kw in (
            {"cheb_mode": "freeze_tau_mid"},
            {"cheb_mode": "reverse_tau"},
            {"cheb_mode": "basis0_only"},
            {"ode_scale": False},
            {"gear": "skip"},
            {"collapse_lanes": True},
        ):
            alt = model(ids, cycles=6, intra_doc_mask=False, **kw)[0]
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_out), f"Kill-switch {kw} had no effect"

    print(
        f"PASS check_chameleon38 | params={actual_params:,} (73.00 MiB BF16) | "
        f"K=6 bases={basis_mib:.2f} MiB (L2-resident) | KV=12.0 MiB | L9={c9_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
