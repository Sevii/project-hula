"""Standalone CPU verification for Weaver-29M (`28,344,556` pretrain / `28,606,700` w/ CTC).

Verifies:
  1. Exact full-width parameter counts (pretrain `28,344,556`, Stage-2 CTC `28,606,700`) & 12.0 MiB KV cache
  2. Exact 4-level FSQ grid `{-1.5, -0.5, +0.5, +1.5}`, byte opcode packing `[0..255]`, and STE gradient pass-through
  3. Disjoint MuonAdamW `param_groups()` hygiene (rank-32 FSQ projections -> AdamW, TapeReader/SymFFN -> Muon)
     and step-0 non-zero finite gradients on all `fsq_gear.*` params + step-1 full-network wake-up
  4. Asymmetric C=0 prefill, cached vs. full-sequence parity (including OOD stretch `C=20`), & doc isolation
  5. Checkpointed vs. uncheckpointed BPTT gradient parity AND exact MoE `_load_total` parity
  6. Optional Stage-2 `ctc_logits()` projection & gradient flow
  7. Zero-training kill-switches (`continuous_bypass`, `corrupt_tape_step`)

Run from repo root:
    .venv/bin/python -m scripts.check_weaver29
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.weaver29 import (
    WEAVER29_CTC_EXACT_PARAMS,
    WEAVER29_EXACT_PARAMS,
    FSQOpcodeTapeGear,
    Weaver29ModelConfig,
    Weaver29Transformer,
)
from shared.muon import MuonAdamW


def _tiny_cfg(**overrides) -> Weaver29ModelConfig:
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
        "n_fsq_groups": 4,
        "fsq_group_dim": 4,
        "max_tape_steps": 16,
        "n_tape_heads": 2,
        "tape_head_dim": 16,
        "d_ff_sym": 96,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Weaver29ModelConfig(**base)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter counts (pretrain & Stage-2 CTC) and 12.0 MiB KV cache
    full_cfg = Weaver29ModelConfig()
    assert full_cfg.expected_param_count() == WEAVER29_EXACT_PARAMS
    full_model = Weaver29Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == WEAVER29_EXACT_PARAMS, f"Expected {WEAVER29_EXACT_PARAMS:,}, got {actual_params:,}"
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024

    ctc_cfg = Weaver29ModelConfig(use_ctc_bridge=True)
    assert ctc_cfg.expected_param_count() == WEAVER29_CTC_EXACT_PARAMS
    ctc_model = Weaver29Transformer(ctc_cfg)
    assert ctc_model.count_parameters() == WEAVER29_CTC_EXACT_PARAMS
    del ctc_model

    # 2. Optimizer param_groups hygiene
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    fg_full = full_model.fsq_gear
    adam_decay_ids = {id(fg_full.w_to_fsq.weight), id(fg_full.w_from_fsq.weight), id(fg_full.w_write.weight)}
    nodecay_ids = {id(fg_full.fsq_scale), id(fg_full.fsq_shift), id(fg_full.e_step), id(fg_full.tape_norm.weight)}
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in adam_decay_ids:
                assert not g["use_muon"] and math.isclose(g["weight_decay"], 0.1)
            if id(p) in nodecay_ids:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
    c9_mflops = full_cfg.training_flops_per_token(2048, 9) / 1e6
    del full_model, cache, fg_full

    # 3. Exact 4-level FSQ grid {-1.5, -0.5, +0.5, +1.5} and byte packing [0..255]
    model = Weaver29Transformer(_tiny_cfg()).train()
    probe_pa = torch.randn(2, 10, 64) * 3.0
    _, _, _, z_snap = model.fsq_gear.emit_step(probe_pa, step_idx=0, fsq_mode="fsq", corrupt_step=2)
    allowed = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    dists = (z_snap.unsqueeze(-1) - allowed).abs().min(dim=-1).values
    assert dists.max().item() < 1e-6, f"FSQ emitted off-grid value: max_dist={dists.max().item()}"
    opcodes = FSQOpcodeTapeGear.pack_opcodes(z_snap, 4, 4)
    assert opcodes.shape == (2, 10, 4) and opcodes.min().item() >= 0 and opcodes.max().item() <= 255

    # 4. Step-0 non-zero grads on ALL fsq_gear.* params (STE pass-through!) + step-1 full-network wake-up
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
            if step_idx == 1 or name.startswith("fsq_gear."):
                assert p.grad.abs().sum().item() > 0.0, f"Dead zero grad on {name} at step {step_idx}"
        assert bool((model.fsq_gear.e_step.grad.abs().sum(dim=-1) > 0).all().item()), "Dead e_step row"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.base.burrow_core.moe.load_balance_bias.mean().abs().item() < 1e-6
    opt.zero_grad(set_to_none=True)

    # 5. Asymmetric C=0 prefill, cached decode parity (including OOD C=20 > max_tape_steps=16!), & doc isolation
    model.eval()
    ids = torch.randint(2, 128, (1, 16))
    for cyc in (0, 2, 4, 20):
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
        kv_doc = model.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(doc_ids[:, :-1], cycles=0, cache=kv_doc, prefix_only=True, intra_doc_mask=True)
        cached_doc_last = model(doc_ids[:, -1:], cycles=4, cache=kv_doc, intra_doc_mask=True)[0]
        torch.testing.assert_close(cached_doc_last[0], cached_doc_last[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cached_doc_last, doc_logits[:, -1:], atol=1e-5, rtol=1e-5)

    # 6. Checkpointed vs. uncheckpointed BPTT gradient & exact MoE load-count parity
    ref_m = Weaver29Transformer(_tiny_cfg(grad_checkpoint_burrow=False)).train()
    ckpt_m = Weaver29Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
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

    # 7. Stage-2 CTC bridge & tape export
    m_ctc = Weaver29Transformer(_tiny_cfg(use_ctc_bridge=True)).train()
    logits_ctc, _, tape_diag = m_ctc(x, cycles=4, return_tape=True)
    assert tape_diag is not None and tape_diag["sym_tape"].shape == (2, 12, 4, 64)
    assert tape_diag["opcodes"].shape == (2, 12, 4, 4)
    ctc_out = m_ctc.ctc_logits(tape_diag["sym_tape"])
    assert ctc_out.shape == (2, 12, 4, 128)
    (logits_ctc.mean() + ctc_out.mean()).backward()
    assert m_ctc.fsq_gear.w_ctc_bridge.weight.grad.abs().sum().item() > 0

    # 8. Kill-switches: continuous_bypass & corrupt_tape_step
    with torch.no_grad():
        base_out = model(ids, cycles=4, intra_doc_mask=False)[0]
        for kw in (
            {"fsq_mode": "continuous_bypass"},
            {"fsq_mode": "corrupt_tape_step", "corrupt_step": 1},
            {"collapse_lanes": True},
        ):
            alt = model(ids, cycles=4, intra_doc_mask=False, **kw)[0]
            assert alt is not None and torch.isfinite(alt).all()
            assert not torch.equal(alt, base_out), f"Kill-switch {kw} had no effect"

    print(
        f"PASS check_weaver29 | params={actual_params:,} (54.06 MiB BF16; w/CTC={WEAVER29_CTC_EXACT_PARAMS:,}) | "
        f"KV=12.0 MiB | C9={c9_mflops:.2f} MFLOP/tok"
    )


if __name__ == "__main__":
    main()
