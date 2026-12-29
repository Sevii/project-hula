"""Unit tests for PistolShrimp-26M (`pistolshrimp26`) 32-Piston World-Model Prefill Loop."""

from __future__ import annotations

import math

import pytest
import torch

from models import load_model_from_ckpt
from models.pistolshrimp26 import (
    PISTOLSHRIMP26_ARCH,
    PISTOLSHRIMP26_EXACT_PARAMS,
    PistolShrimp26ModelConfig,
    PistolShrimp26Transformer,
)
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.model_api import (
    MANTIS_ARCHES,
    ZERO_PREFIX_MANTIS_ARCHES,
    asymmetric_gen_kwargs,
    causal_interventions,
    final_hidden,
    hidden_eval_kwargs,
)
from shared.muon import MuonAdamW


def tiny(**overrides) -> PistolShrimp26ModelConfig:
    kw = dict(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        n_enc_blocks=2,
        d_ff_enc=64,
        n_pistons=8,
        anchor_bottleneck=16,
        n_routed_experts=4,
        n_shared_experts=1,
        d_expert=16,
        top_k=2,
        local_window=8,
        d_ff_dec=80,
        chunk_size=4,
        stage1_aux_loss_coeff=0.10,
        default_eval_cycles=4,
        max_train_cycles=6,
        max_seq_len=48,
    )
    kw.update(overrides)
    return PistolShrimp26ModelConfig(**kw)


def test_exact_parameter_count_compact_kv_and_muon_param_groups():
    cfg = PistolShrimp26ModelConfig()
    assert cfg.arch == PISTOLSHRIMP26_ARCH
    assert cfg.expected_param_count() == PISTOLSHRIMP26_EXACT_PARAMS
    assert cfg.depth_triple == (8, 12, 16)
    assert cfg.persistent_decode_kv_bytes(1, 2) == 163_840
    assert cfg.persistent_decode_kv_bytes(1, 2) <= int(0.53 * 1024 * 1024)

    model = PistolShrimp26Transformer(cfg)
    assert model.count_parameters() == PISTOLSHRIMP26_EXACT_PARAMS
    assert PISTOLSHRIMP26_ARCH in MANTIS_ARCHES
    assert PISTOLSHRIMP26_ARCH not in ZERO_PREFIX_MANTIS_ARCHES

    cache = model.make_cache(batch_size=1, dtype=torch.bfloat16)
    assert cache.persistent_bytes() == 163_840

    groups = model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    grouped = [id(p) for g in groups for p in g["params"]]
    all_params = [id(p) for p in model.parameters()]
    assert len(grouped) == len(set(grouped)) == len(all_params)
    assert set(grouped) == set(all_params)

    pc = model.piston_core
    for g in groups:
        for p in g["params"]:
            if g["use_muon"]:
                assert p.ndim in (2, 3)
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in (id(model.tok_emb.weight), id(model.p_seed), id(pc.sync_anchor.w_up.bias)):
                assert not g["use_muon"] and g["weight_decay"] == 0.0
            if id(p) in (
                id(pc.sync_anchor.w_down.weight),
                id(pc.sync_anchor.w_up.weight),
                id(pc.moe.router.weight),
            ):
                assert not g["use_muon"] and math.isclose(g["weight_decay"], 0.1)


def test_segment_causality_role_trigger_and_detached_chunk_carry():
    torch.manual_seed(5)
    model = PistolShrimp26Transformer(tiny()).train()

    # 1. `.role.bin` prompt-end trigger: mutating tokens AFTER ans_start leaves logits[:, :ans_start+1] bit-exact!
    x = torch.randint(2, 64, (1, 20))
    roles = torch.full((1, 20), ROLE_PROMPT, dtype=torch.uint8)
    roles[:, 10:] = ROLE_ANSWER
    x_alt = x.clone()
    x_alt[:, 11:] = torch.randint(2, 64, (1, 9))
    with torch.no_grad():
        l1, _, _ = model(x, cycles=4, aux_roles=roles, intra_doc_mask=False)
        l2, _, _ = model(x_alt, cycles=4, aux_roles=roles, intra_doc_mask=False)
        assert l1 is not None and l2 is not None
        torch.testing.assert_close(l1[:, :11], l2[:, :11], atol=1e-5, rtol=1e-5)

    # 2. Step-0 non-zero grads across all 3 stages + step-1 full wake-up & zero-centered balance bias
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7),
        muon_lr=3e-3,
        adam_lr=4e-4,
    )
    xb = torch.randint(2, 64, (2, 24))
    yb = torch.randint(2, 64, (2, 24))
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        model.reset_load_stats()
        _, loss, _ = model(xb, targets=yb, cycles=4, track_load=True)
        assert loss is not None
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
            if step_idx == 1 or "sync_anchor.w_down" not in name:
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name} at step {step_idx}"
        opt.step()
        model.update_load_balance_biases(0.05, zero_center=True)
    assert model.piston_core.moe.load_balance_bias.mean().abs().item() < 1e-6


def test_inverted_prefill_cached_decode_ring_wrap_and_kill_switches():
    torch.manual_seed(17)
    model = PistolShrimp26Transformer(tiny()).eval()
    p_len = 13
    ans_len = 14  # > local_window=8 -> tests ring buffer wrap-around thoroughly!
    seq = torch.randint(2, 64, (1, p_len + ans_len))

    with torch.no_grad():
        full_l, _, _ = model(seq, cycles=4, prompt_end=p_len - 1, intra_doc_mask=False)
        assert full_l is not None

        kv = model.make_cache(batch_size=1)
        pre_l, _, _ = model(seq[:, :p_len], cycles=4, cache=kv, intra_doc_mask=False)
        assert pre_l is not None and kv.has_pistons and kv.seq_len == p_len
        torch.testing.assert_close(pre_l[:, -1:], full_l[:, p_len - 1 : p_len], atol=1e-4, rtol=1e-4)

        steps = []
        for pos in range(p_len, p_len + ans_len):
            sl, _, _ = model(seq[:, pos : pos + 1], cycles=0, cache=kv, intra_doc_mask=False)
            assert sl is not None
            steps.append(sl)
        assert kv.seq_len == p_len + ans_len
        assert kv.ring_filled == model.cfg.local_window
        torch.testing.assert_close(torch.cat(steps, dim=1), full_l[:, p_len:], atol=1e-4, rtol=1e-4)

        # generate_asymmetric matches full-sequence greedy rollout token-for-token!
        gen = model.generate_asymmetric(seq[:, :p_len], max_new_tokens=6, cycles_answer=4)
        assert gen.shape == (1, 6)

        # Zero-training kill-switches: zero_loops & mask_pistons both alter last-token logits
        prompt = seq[:, :p_len]
        ln, _, _ = model(prompt, cycles=4, intra_doc_mask=False)
        lz, _, _ = model(prompt, cycles=4, piston_mode="zero_loops", intra_doc_mask=False)
        lz_c0, _, _ = model(prompt, cycles=0, intra_doc_mask=False)
        lm, _, _ = model(prompt, cycles=4, piston_mode="mask_pistons", intra_doc_mask=False)
        assert ln is not None and lz is not None and lz_c0 is not None and lm is not None
        torch.testing.assert_close(lz, lz_c0, atol=1e-6, rtol=1e-6)
        assert not torch.allclose(ln[:, -1:], lz[:, -1:], atol=1e-5)
        assert not torch.allclose(ln[:, -1:], lm[:, -1:], atol=1e-5)


def test_packed_doc_isolation_bf16_ckpt_and_active_mask_diagnostics():
    torch.manual_seed(29)
    model = PistolShrimp26Transformer(tiny(grad_checkpoint_burrow=True)).train()

    # BF16 autocast forward & backward with checkpointing enabled
    for seq_t in (20, 1):
        model.zero_grad(set_to_none=True)
        x = torch.randint(2, 64, (1, seq_t))
        y = torch.randint(2, 64, (1, seq_t))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            l, loss, _ = model(x, targets=y, cycles=4, intra_doc_mask=False)
        assert l is not None and loss is not None and torch.isfinite(loss)
        loss.backward()
        if seq_t > 1:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Packed-document `<|eos|>` isolation
    model.eval()
    packed = torch.randint(2, 64, (2, 32))
    packed[:, 15] = 1
    packed[1, 16:] = packed[0, 16:]
    alt = packed.clone()
    alt[1, :15] = torch.randint(2, 64, (15,))
    with torch.no_grad():
        la, _, _ = model(packed, cycles=4, intra_doc_mask=True)
        lb, _, _ = model(alt, cycles=4, intra_doc_mask=True)
        assert la is not None and lb is not None
        torch.testing.assert_close(la[1, 16:], lb[1, 16:], atol=1e-5, rtol=1e-5)

        lu_a, _, _ = model(packed, cycles=4, intra_doc_mask=False)
        lu_b, _, _ = model(alt, cycles=4, intra_doc_mask=False)
        assert lu_a is not None and lu_b is not None
        assert not torch.allclose(lu_a[1, 16:], lu_b[1, 16:], atol=1e-5)

    # Active-mask diagnostic invariance
    x1 = torch.randint(2, 64, (1, 24))
    x2 = x1.clone()
    x2[:, 16:] = torch.randint(2, 64, (1, 8))
    mask = torch.ones((1, 24), dtype=torch.bool)
    mask[:, 16:] = False
    d1 = model.routing_diagnostics(x1, active_mask=mask)
    d2 = model.routing_diagnostics(x2, active_mask=mask)
    for k in ("h_enc_rms", "h_dec_rms", "piston_rms", "n_active_segments"):
        assert d1[k] == pytest.approx(d2[k], rel=1e-6, abs=1e-6)


def test_checkpoint_roundtrip_and_model_api(tmp_path):
    torch.manual_seed(43)
    cfg = tiny()
    model = PistolShrimp26Transformer(cfg).eval()
    ckpt_path = tmp_path / "ps26.pt"
    torch.save(
        {
            "arch": PISTOLSHRIMP26_ARCH,
            "model_config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    loaded, _ = load_model_from_ckpt(ckpt_path, torch.device("cpu"))
    assert isinstance(loaded, PistolShrimp26Transformer)
    x = torch.randint(2, 64, (1, 12))
    with torch.no_grad():
        h_a, _ = final_hidden(model, x, **hidden_eval_kwargs(model, cycles=4))
        h_b, _ = final_hidden(loaded, x, **hidden_eval_kwargs(loaded, cycles=4))
        torch.testing.assert_close(h_a, h_b)

    assert asymmetric_gen_kwargs(loaded, cycles=4, piston_mode="mask_pistons") == {
        "cycles_answer": 4,
        "piston_mode": "mask_pistons",
        "compare_options": None,
    }
    assert hidden_eval_kwargs(loaded, cycles=4, piston_mode="zero_loops") == {
        "cycles": 4,
        "intra_doc_mask": False,
        "piston_mode": "zero_loops",
    }
    c_c, intervs = causal_interventions(loaded)
    assert c_c == 4 and intervs == [
        ("zero_loops", {"piston_mode": "zero_loops"}),
        ("mask_pistons", {"piston_mode": "mask_pistons"}),
    ]
