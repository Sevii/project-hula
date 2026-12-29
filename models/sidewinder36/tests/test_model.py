"""Unit tests for Sidewinder-36M (`sidewinder36`) Diagonal Space-Time Wavefront Pipeline."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models import load_model_from_ckpt
from models.sidewinder36 import (
    SIDEWINDER36_ARCH,
    SIDEWINDER36_EXACT_PARAMS,
    Sidewinder36ModelConfig,
    Sidewinder36Transformer,
)
from shared.model_api import (
    MANTIS_ARCHES,
    ZERO_PREFIX_MANTIS_ARCHES,
    asymmetric_gen_kwargs,
    causal_interventions,
    final_hidden,
    hidden_eval_kwargs,
)
from shared.muon import MuonAdamW


def tiny(**overrides) -> Sidewinder36ModelConfig:
    kw = dict(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_coda=80,
        anchor_bottleneck=16,
        draft_bottleneck=16,
        n_core_blocks=2,
        n_stages=4,
        n_routed_experts=4,
        n_shared_experts=1,
        d_expert=16,
        top_k=2,
        default_eval_cycles=4,
        max_train_cycles=4,
        max_seq_len=48,
    )
    kw.update(overrides)
    return Sidewinder36ModelConfig(**kw)


def test_exact_parameter_count_kv_budget_and_muon_param_groups():
    cfg = Sidewinder36ModelConfig()
    assert cfg.arch == SIDEWINDER36_ARCH
    assert cfg.expected_param_count() == SIDEWINDER36_EXACT_PARAMS
    assert cfg.depth_triple == (4, 4, 4)
    assert cfg.n_kv_banks == 9
    assert cfg.persistent_kv_bytes(1, 2048, 2) == 18 * 1024 * 1024

    model = Sidewinder36Transformer(cfg)
    assert model.count_parameters() == SIDEWINDER36_EXACT_PARAMS
    assert SIDEWINDER36_ARCH in MANTIS_ARCHES
    assert SIDEWINDER36_ARCH not in ZERO_PREFIX_MANTIS_ARCHES
    assert model.prefix_cycles == 4

    cache = model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16)
    assert cache.persistent_bytes() == 18 * 1024 * 1024

    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    grouped = [id(p) for g in groups for p in g["params"]]
    all_params = [id(p) for p in model.parameters()]
    assert len(grouped) == len(set(grouped)) == len(all_params)
    assert set(grouped) == set(all_params)

    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in (
                id(model.tok_emb.weight),
                id(model.e_stage),
                id(model.sync_anchor.w_up.bias),
            ):
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in (
                id(model.draft_adapter.w_d1.weight),
                id(model.draft_adapter.w_d2.weight),
                id(model.sync_anchor.w_down.weight),
                id(model.sync_anchor.w_up.weight),
                *(id(blk.moe.router.weight) for blk in model.core_blocks),
            ):
                assert not g["use_muon"] and math.isclose(g["weight_decay"], 0.1)


def test_dual_loss_exactness_and_step0_to_step1_gradients():
    torch.manual_seed(7)
    model = Sidewinder36Transformer(tiny()).train()
    x = torch.randint(2, 64, (2, 16))
    y = torch.randint(2, 64, (2, 16))

    logits4, loss, _ = model(x, targets=y, cycles=4, intra_doc_mask=False)
    assert logits4 is not None and loss is not None
    with torch.no_grad():
        logits1, _, _ = model(x, cycles=1, decode_mode="stage1_only", intra_doc_mask=False)
        assert logits1 is not None
        ce4 = F.cross_entropy(logits4.float().reshape(-1, 64), y.reshape(-1))
        ce1 = F.cross_entropy(logits1.float().reshape(-1, 64), y.reshape(-1))
        t_kl = model.cfg.kl_temp
        p4 = F.softmax(logits4.float().reshape(-1, 64) / t_kl, dim=-1)
        log_p4 = F.log_softmax(logits4.float().reshape(-1, 64) / t_kl, dim=-1)
        log_p1 = F.log_softmax(logits1.float().reshape(-1, 64) / t_kl, dim=-1)
        kl = (p4 * (log_p4 - log_p1)).sum(dim=-1).mean()
        expected = 0.75 * ce4 + 0.15 * ce1 + 0.10 * (t_kl**2) * kl
        assert loss.item() == pytest.approx(expected.item(), rel=1e-5, abs=1e-5)

    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        _, step_loss, _ = model(x, targets=y, cycles=4, track_load=True)
        assert step_loss is not None
        step_loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
            if step_idx == 1 or name.startswith(("draft_adapter.", "e_stage", "core_blocks.")):
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()
        stats = model.update_load_balance_biases(0.05, zero_center=True)
        assert "c0_load_entropy" in stats and "c1_load_entropy" in stats
    for blk in model.core_blocks:
        assert blk.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_wavefront_lossless_bit_exact_with_serial_stage4_including_rollbacks_and_eos():
    torch.manual_seed(11)
    model = Sidewinder36Transformer(tiny()).eval()

    # Verify exact parity across edge-case lengths: 1, 2, 3, 4, 5, 15 (exercises ramp-up, M=4 steady state,
    # retro-splice rollbacks, and drain-out)
    prompt = torch.randint(2, 64, (1, 9))
    for max_new in (1, 2, 3, 4, 5, 15):
        ser = model.generate_asymmetric(prompt, max_new_tokens=max_new, decode_mode="serial_stage4")
        wf, stats = model.generate_wavefront(prompt, max_new_tokens=max_new)
        wf_api = model.generate_asymmetric(prompt, max_new_tokens=max_new, decode_mode="wavefront_lossless")
        assert torch.equal(ser, wf), f"Mismatch at max_new={max_new}: {ser.tolist()} vs {wf.tolist()}"
        assert torch.equal(wf, wf_api)
        assert stats["tokens_emitted"] == ser.shape[1]

    # Perturb Stage-1 draft_adapter so Stage 1 frequently disagrees with Stage 4 -> forces retro-splice rollbacks
    # and proves wavefront_lossless STILL matches serial_stage4 bit-identically!
    with torch.no_grad():
        model.draft_adapter.w_d2.weight.normal_(mean=0.0, std=2.0)
    ser_rb = model.generate_asymmetric(prompt, max_new_tokens=15, decode_mode="serial_stage4")
    wf_rb, stats_rb = model.generate_wavefront(prompt, max_new_tokens=15)
    assert stats_rb["rollbacks"] > 0
    assert torch.equal(ser_rb, wf_rb), f"Rollback mismatch: {ser_rb.tolist()} vs {wf_rb.tolist()}"

    # Early EOS stopping parity: pick a token that serial_stage4 emits mid-rollout as eos_id
    mid_tok = int(ser_rb[0, 5].item())
    ser_eos = model.generate_asymmetric(prompt, max_new_tokens=15, eos_id=mid_tok, decode_mode="serial_stage4")
    wf_eos, _ = model.generate_wavefront(prompt, max_new_tokens=15, eos_id=mid_tok)
    assert torch.equal(ser_eos, wf_eos)
    assert int(wf_eos[0, -1].item()) == mid_tok

    # stage1_only kill-switch produces a distinct trajectory & logits from serial_stage4
    s1 = model.generate_asymmetric(prompt, max_new_tokens=12, decode_mode="stage1_only")
    assert not torch.equal(s1, ser_rb[:, :12])


def test_cached_incremental_decode_parity_and_packed_doc_isolation():
    torch.manual_seed(23)
    model = Sidewinder36Transformer(tiny()).eval()
    seq = torch.randint(2, 64, (1, 16))

    with torch.no_grad():
        full_l, _, _ = model(seq, cycles=4, intra_doc_mask=False)
        assert full_l is not None
        cache = model.make_cache(batch_size=1, max_seq_len=32)
        model(seq[:, :10], cycles=model.prefix_cycles, cache=cache, prefix_only=True, intra_doc_mask=False)
        assert cache.seq_len == 10
        chunks = []
        for pos in range(10, 16):
            step_l, _, _ = model(seq[:, pos : pos + 1], cycles=4, cache=cache, intra_doc_mask=False)
            assert step_l is not None
            chunks.append(step_l)
        assert cache.seq_len == 16
        torch.testing.assert_close(torch.cat(chunks, dim=1), full_l[:, 10:], atol=1e-4, rtol=1e-4)

        # Packed document isolation across `<|eos|>` boundary
        packed = torch.randint(2, 64, (2, 20))
        packed[:, 9] = 1
        packed[1, 10:] = packed[0, 10:]
        alt = packed.clone()
        alt[1, :9] = torch.randint(2, 64, (9,))
        la, _, _ = model(packed, cycles=4, intra_doc_mask=True)
        lb, _, _ = model(alt, cycles=4, intra_doc_mask=True)
        assert la is not None and lb is not None
        torch.testing.assert_close(la[1, 10:], lb[1, 10:], atol=1e-5, rtol=1e-5)

        # Negative control without intra_doc_mask detects cross-document leakage
        lu_a, _, _ = model(packed, cycles=4, intra_doc_mask=False)
        lu_b, _, _ = model(alt, cycles=4, intra_doc_mask=False)
        assert lu_a is not None and lu_b is not None
        assert not torch.allclose(lu_a[1, 10:], lu_b[1, 10:], atol=1e-5)


def test_bf16_autocast_grad_checkpoint_and_active_mask_diagnostics():
    torch.manual_seed(31)
    model = Sidewinder36Transformer(tiny(grad_checkpoint_burrow=True)).train()
    for seq_t in (16, 1):
        model.zero_grad(set_to_none=True)
        x = torch.randint(2, 64, (1, seq_t))
        y = torch.randint(2, 64, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, loss, _ = model(x, targets=y, cycles=4, intra_doc_mask=False)
        assert logits is not None and loss is not None and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Active-mask diagnostic & load-count invariance
    model.eval()
    x1 = torch.randint(2, 64, (1, 16))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(2, 64, (1, 6))
    mask = torch.ones((1, 16), dtype=torch.bool)
    mask[:, 10:] = False
    d1 = model.routing_diagnostics(x1, active_mask=mask)
    d2 = model.routing_diagnostics(x2, active_mask=mask)
    for k in d1:
        assert d1[k] == pytest.approx(d2[k], rel=1e-6, abs=1e-6)


def test_checkpoint_roundtrip_and_model_api(tmp_path):
    torch.manual_seed(41)
    cfg = tiny()
    model = Sidewinder36Transformer(cfg).eval()
    ckpt_path = tmp_path / "sw36.pt"
    torch.save(
        {
            "arch": SIDEWINDER36_ARCH,
            "model_config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    loaded, _ = load_model_from_ckpt(ckpt_path, torch.device("cpu"))
    assert isinstance(loaded, Sidewinder36Transformer)
    x = torch.randint(2, 64, (1, 10))
    with torch.no_grad():
        h_a, _ = final_hidden(model, x, **hidden_eval_kwargs(model, cycles=4))
        h_b, _ = final_hidden(loaded, x, **hidden_eval_kwargs(loaded, cycles=4))
        torch.testing.assert_close(h_a, h_b)

    assert asymmetric_gen_kwargs(loaded, cycles=4, decode_mode="stage1_only") == {
        "cycles_answer": 4,
        "decode_mode": "stage1_only",
        "compare_options": None,
    }
    assert hidden_eval_kwargs(loaded, cycles=4, decode_mode="stage1_only") == {
        "cycles": 4,
        "intra_doc_mask": False,
        "decode_mode": "stage1_only",
    }
    c_c, intervs = causal_interventions(loaded)
    assert c_c == 4 and intervs == [("stage1_only", {"decode_mode": "stage1_only"})]
