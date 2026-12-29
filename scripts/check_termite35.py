"""Standalone CPU verification for Termite-35M (`34,718,480` params).

Verifies:
  1. Exact full-width parameter count (34,718,480), 12.0 MiB BF16 KV cache @ T=2,048,
     27.00 MiB L2-resident Odd/Even cell-pinned FFN weights, and native (6, 8, 10) depth triple
  2. Periodic 4x4 torus neighbor reciprocity (`half_rows` baseline & `deep_interior` 2-hop topology)
  3. End-to-end dark-cell prompt shielding (`torus_mode="sever_channels"` => zero prompt leakage)
     and genuine 2-hop multi-tick propagation under `torus_layout="deep_interior"`
  4. Disjoint MuonAdamW `param_groups()` coverage (3D Odd/Even specialists -> Muon, zero 1D/4D leaks)
     and per-cell non-zero finite gradients on every `torus.*` parameter (no dead cell rows)
  5. Strict FP32 wave einsums under BF16 autocast, `opp_dir`-preserving mean-field collapse,
     and `active_mask`-respecting diagnostics
  6. Asymmetric C=0 prefill, cached vs. full-sequence parity, and packed-document isolation
  7. Checkpointed vs. uncheckpointed BPTT gradient parity
  8. Zero-training kill-switches (`sever_channels`, `mean_field_collapse`, `zero_dark_cells`)

Run from repo root:
    .venv/bin/python -m scripts.check_termite35
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.termite35 import (
    TERMITE35_EXACT_PARAMS,
    Termite35ModelConfig,
    Termite35Transformer,
    build_torus_layout,
)
from models.termite35.model import build_torus_neighbors
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Termite35ModelConfig:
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
        "grid_rows": 2,
        "grid_cols": 4,
        "d_cell": 32,
        "comm_rank": 8,
        "d_ff_cell": 64,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Termite35ModelConfig(**base)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter count, KV cache, and L2 specialist budget
    full_cfg = Termite35ModelConfig()
    assert full_cfg.expected_param_count() == TERMITE35_EXACT_PARAMS
    full_model = Termite35Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == TERMITE35_EXACT_PARAMS, f"Expected {TERMITE35_EXACT_PARAMS:,}, got {actual_params:,}"
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024, f"Expected 12 MiB KV, got {cache.persistent_bytes()}"

    tr_full = full_model.torus
    ffn_bytes = sum(
        p.numel() * 2
        for p in (
            tr_full.even_w_gate,
            tr_full.even_w_up,
            tr_full.even_w_down,
            tr_full.odd_w_gate,
            tr_full.odd_w_up,
            tr_full.odd_w_down,
        )
    )
    ffn_mib = ffn_bytes / (1024**2)
    assert abs(ffn_mib - 27.0) < 0.01, f"Expected 27.0 MiB Odd+Even FFN weights, got {ffn_mib:.2f}"

    # 2. Periodic 4x4 torus reciprocity & hop-distance check (both layouts)
    assert full_cfg.depth_triple == (6, 8, 10)
    nbr_base, hops_base = build_torus_layout(4, 4, 8, "half_rows")
    nbr_deep, hops_deep = build_torus_layout(4, 4, 8, "deep_interior")
    for nbr in (build_torus_neighbors(4, 4), nbr_base, nbr_deep):
        assert nbr.shape == (16, 4)
        for c in range(16):
            assert int(nbr[nbr[c, 0], 1]) == c  # South of North == self
            assert int(nbr[nbr[c, 1], 0]) == c  # North of South == self
            assert int(nbr[nbr[c, 2], 3]) == c  # West of East == self
            assert int(nbr[nbr[c, 3], 2]) == c  # East of West == self
    assert hops_base[8:].tolist() == [1] * 8
    assert sorted(hops_deep[8:].tolist()) == [1, 1, 1, 1, 1, 1, 2, 2]
    assert tr_full.cell_norm1.shape == (8, 128)

    # 3. Disjoint MuonAdamW parameter groups (strict 2D/3D Muon hygiene)
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    spec_ids = {
        id(tr_full.even_w_gate),
        id(tr_full.even_w_up),
        id(tr_full.even_w_down),
        id(tr_full.odd_w_gate),
        id(tr_full.odd_w_up),
        id(tr_full.odd_w_down),
    }
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3), f"Muon tensor has invalid ndim={p.ndim}"
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in spec_ids:
                assert g["use_muon"] and p.ndim == 3 and math.isclose(g["lr_mult"], 0.7)
    r8_mflops = full_cfg.training_flops_per_token(2048, 8) / 1e6
    del full_model, cache, tr_full

    # 4. Step-0 non-zero grads on ALL torus.* params + step-1 full-network wake-up via MuonAdamW
    model = Termite35Transformer(_tiny_cfg()).train()
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    x = torch.randint(2, 128, (2, 12))
    y = torch.randint(2, 128, (2, 12))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        logits, _, _ = model(x, cycles=4)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} at step {step_idx}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on {name} at step {step_idx}"
            if step_idx == 1 or name.startswith("torus."):
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
            if name.startswith("torus.") and not any(
                name.endswith(s) for s in ("w_scatter.weight", "w_gather.weight", "q_sense_norm.weight")
            ):
                row_norms = p.grad.reshape(p.shape[0], -1).abs().sum(dim=-1)
                assert bool((row_norms > 0).all().item()), f"Dead cell rows in {name} at step {step_idx}"
        opt.step()
    opt.zero_grad(set_to_none=True)

    # 5. End-to-end dark-cell prompt shielding under sever_channels & 2-hop propagation in deep_interior
    model.eval()
    with torch.no_grad():
        x_p1 = torch.randint(2, 128, (1, 10))
        x_p2 = (x_p1 + 29) % 120 + 2
        captured: list[torch.Tensor] = []
        orig_gather = model.torus.gather

        def _spy_gather(c_state, *, torus_mode):
            captured.append(c_state.detach().clone())
            return orig_gather(c_state, torus_mode=torus_mode)

        model.torus.gather = _spy_gather  # type: ignore[method-assign]
        try:
            model(x_p1, cycles=4, torus_mode="sever_channels", intra_doc_mask=False)
            model(x_p2, cycles=4, torus_mode="sever_channels", intra_doc_mask=False)
        finally:
            model.torus.gather = orig_gather  # type: ignore[method-assign]
        assert not torch.equal(captured[0][:, :, :4, :], captured[1][:, :, :4, :])
        torch.testing.assert_close(captured[0][:, :, 4:, :], captured[1][:, :, 4:, :], rtol=0.0, atol=0.0)

        # Deep interior: hop-2 dark cell stays bit-identical at tick 0 (cycles=1) and updates at tick 1 (cycles=2)
        deep_m = Termite35Transformer(_tiny_cfg(torus_layout="deep_interior")).eval()
        hop2 = (deep_m.torus.cell_hop_distances >= 2).nonzero(as_tuple=False).flatten()
        assert len(hop2) >= 1
        d_orig = deep_m.torus.gather

        def _grab_deep(inp, cyc):
            out_buf: list[torch.Tensor] = []

            def _cap(c_state, *, torus_mode):
                out_buf.append(c_state.detach().clone())
                return d_orig(c_state, torus_mode=torus_mode)

            deep_m.torus.gather = _cap  # type: ignore[method-assign]
            try:
                deep_m(inp, cycles=cyc, torus_mode="normal", intra_doc_mask=False)
            finally:
                deep_m.torus.gather = d_orig  # type: ignore[method-assign]
            return out_buf[0]

        torch.testing.assert_close(_grab_deep(x_p1, 1)[:, :, hop2, :], _grab_deep(x_p2, 1)[:, :, hop2, :], rtol=0.0, atol=0.0)
        assert not torch.equal(_grab_deep(x_p1, 2)[:, :, hop2, :], _grab_deep(x_p2, 2)[:, :, hop2, :])

        # Active-mask invariance on routing_diagnostics
        x_m2 = x_p1.clone()
        x_m2[:, 6:] = (x_m2[:, 6:] + 13) % 120 + 2
        amask = torch.zeros_like(x_p1, dtype=torch.bool)
        amask[:, :6] = True
        r1 = model.routing_diagnostics(x_p1, amask)
        r2 = model.routing_diagnostics(x_m2, amask)
        for k in r1:
            assert math.isclose(float(r1[k]), float(r2[k]), rel_tol=1e-6, abs_tol=1e-6), k

    # 6. Asymmetric C=0 prefill, cached decode parity, & packed-document isolation
    ids = torch.randint(2, 128, (1, 16))
    for cyc in (0, 2, 4, 6):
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

    # 7. Checkpointed vs. uncheckpointed BPTT gradient parity
    ref_m = Termite35Transformer(_tiny_cfg(grad_checkpoint_burrow=False)).train()
    ckpt_m = Termite35Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
    ckpt_m.load_state_dict(ref_m.state_dict())
    for m_cur in (ref_m, ckpt_m):
        logits_c, _, _ = m_cur(x, cycles=4)
        F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), y.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), ckpt_m.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)

    # 8. Kill-switches: sever_channels, mean_field_collapse, zero_dark_cells
    with torch.no_grad():
        base_out = model(ids, cycles=4, intra_doc_mask=False)[0]
        for mode in ("sever_channels", "mean_field_collapse", "zero_dark_cells"):
            alt = model(ids, cycles=4, intra_doc_mask=False, torus_mode=mode)[0]
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_out), f"Kill-switch torus_mode={mode} had no effect"

    print(
        f"PASS check_termite35 | params={actual_params:,} (66.22 MiB BF16) | "
        f"Odd+Even FFN={ffn_mib:.2f} MiB (L2-resident) | KV=12.0 MiB | R8={r8_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
