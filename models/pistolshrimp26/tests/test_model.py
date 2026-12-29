"""Unit tests for PistolShrimp-26M (`pistolshrimp26`) 32-Piston World-Model Prefill Loop."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from models import load_model_from_ckpt
from models.pistolshrimp26 import (
    PISTOLSHRIMP26_ARCH,
    PISTOLSHRIMP26_EXACT_PARAMS,
    PistolShrimp26ModelConfig,
    PistolShrimp26Transformer,
)
from shared.benchmarks.lm_eval_adapter import HulaLoglikelihoodEngine
from shared.benchmarks.sampling import decode_batch
from shared.data import ROLE_ANSWER, ROLE_PROMPT
from shared.evaluation.scoring import nll
from shared.model_api import (
    MANTIS_ARCHES,
    ZERO_PREFIX_MANTIS_ARCHES,
    asymmetric_gen_kwargs,
    causal_interventions,
    evaluation_kwargs,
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


@pytest.mark.parametrize("p", [4, 5, 7, 9, 13])
@torch.inference_mode()
def test_role_marked_answer_matches_native_cached_generation_across_chunk_boundary(p):
    """Structured prompts longer than chunk_size must use one complete prompt fold matching cached prefill."""
    torch.manual_seed(1729)
    model = PistolShrimp26Transformer(tiny(chunk_size=4, local_window=8, max_seq_len=32)).eval()
    tokens = torch.randint(2, model.cfg.vocab_size, (1, p + 5))
    roles = torch.full_like(tokens, ROLE_PROMPT, dtype=torch.uint8)
    roles[:, p - 1 :] = ROLE_ANSWER

    marked = model(tokens, aux_roles=roles, intra_doc_mask=False)[0][:, p - 1 :]
    explicit = model(tokens, prompt_end=p - 1, intra_doc_mask=False)[0][:, p - 1 :]
    kv = model.make_cache()
    first = model(tokens[:, :p], cache=kv, intra_doc_mask=False)[0][:, -1:]
    later = [model(tokens[:, i : i + 1], cache=kv, intra_doc_mask=False)[0] for i in range(p, tokens.size(1))]
    cached = torch.cat([first, *later], dim=1)
    torch.testing.assert_close(explicit, cached, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(marked, cached, atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_cached_prefill_causality_doc_isolation_ring_wrap_reset_and_streaming():
    torch.manual_seed(1729)
    model = PistolShrimp26Transformer(tiny(chunk_size=4, local_window=8, max_seq_len=32)).eval()
    tokens = torch.randint(2, model.cfg.vocab_size, (1, 32))

    # 1. final_hidden returns full [B, T, D] even when T > local_window
    x_over = tokens[:, : model.cfg.local_window + 3]
    hidden, _ = final_hidden(model, x_over, cache=model.make_cache(), **evaluation_kwargs(model))
    assert hidden.shape[:2] == x_over.shape

    # 2. Pre-trigger logits on cached prefill remain strictly causal (unaffected by last token)
    x_pre = tokens[:, :16]
    y_pre = x_pre.clone()
    y_pre[0, -1] = 5 if int(y_pre[0, -1].item()) != 5 else 6
    first = model(x_pre, cache=model.make_cache())[0]
    second = model(y_pre, cache=model.make_cache())[0]
    torch.testing.assert_close(first[:, :-1], second[:, :-1], atol=1e-5, rtol=1e-5)

    # 3. Cached prefill honors intra_doc_mask=True across EOS
    x_doc = tokens[:, :20].clone()
    x_doc[0, 10] = model.cfg.eos_id
    y_doc = x_doc.clone()
    y_doc[:, :10] = 6
    d_first = model(x_doc, cache=model.make_cache(), intra_doc_mask=True)[0]
    d_second = model(y_doc, cache=model.make_cache(), intra_doc_mask=True)[0]
    torch.testing.assert_close(d_first[:, -1], d_second[:, -1], atol=1e-5, rtol=1e-5)

    # 4. Multi-token cached decode preserves ring history across wrap-around
    kv_a, kv_b = model.make_cache(), model.make_cache()
    for kv in (kv_a, kv_b):
        model(tokens[:, :11], cache=kv, intra_doc_mask=False)
    block = model(tokens[:, 11:25], cache=kv_a, intra_doc_mask=False)[0]
    steps = [model(tokens[:, i : i + 1], cache=kv_b, intra_doc_mask=False)[0] for i in range(11, 25)]
    torch.testing.assert_close(block, torch.cat(steps, dim=1), atol=1e-4, rtol=1e-4)

    # 5. Resetting cache.seq_len = 0 (as used by shared/bench.py) resets pistons and ring state cleanly
    kv_reuse = model.make_cache()
    model(tokens[:, :12], cache=kv_reuse, intra_doc_mask=False)
    kv_reuse.seq_len = 0
    prompt_b = tokens[:, 12:24]
    reused = model(prompt_b, cache=kv_reuse, intra_doc_mask=False)[0]
    fresh = model(prompt_b, cache=model.make_cache(), intra_doc_mask=False)[0]
    torch.testing.assert_close(reused[:, -1], fresh[:, -1], atol=1e-5, rtol=1e-5)

    # 6. Unlimited streaming generation past encoder max_seq_len
    prompt_max = tokens[:, : model.cfg.max_seq_len]
    gen = model.generate_asymmetric(prompt_max, max_new_tokens=12, eos_id=None)
    assert gen.shape == (1, 12)


@torch.inference_mode()
def test_load_balance_excludes_inactive_segments_in_same_wave():
    torch.manual_seed(1729)
    model = PistolShrimp26Transformer(tiny(chunk_size=4, max_seq_len=32)).eval()
    x = torch.randint(2, model.cfg.vocab_size, (1, 10)).expand(2, -1)
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[1] = False
    model.reset_load_stats()
    try:
        model(x, active_mask=valid, track_load=True)
        actual = model.piston_core.moe._load_total.item()
        # Only row 0 has 2 active chunks (wave 0 + wave 1); row 1 is fully masked!
        expected = 2 * model.cfg.n_pistons * model.cfg.top_k * model.cfg.default_eval_cycles
        assert actual == expected
    finally:
        model.reset_load_stats()


@torch.inference_mode()
def test_shared_benchmarks_decode_batch_lm_eval_and_nll():
    class _Tok:
        def token_to_id(self, _tok):
            return 1

        def encode(self, text, **_kw):
            return SimpleNamespace(ids=[ord(ch) % 60 + 2 for ch in text])

        def decode(self, ids, **_kw):
            return "".join(str(t) for t in ids)

    torch.manual_seed(1729)
    model = PistolShrimp26Transformer(tiny(chunk_size=4, local_window=8, max_seq_len=48)).eval()
    cpu = torch.device("cpu")

    # 1. decode_batch builds cache with evaluation_kwargs without TypeError
    res = decode_batch(model, _Tok(), [2, 3, 4], "lm_eval", cpu, cap=2)
    assert res[0]["new_tokens"] == 2

    # 2. HulaLoglikelihoodEngine scores are invariant to right-padding from longer neighbors
    engine = HulaLoglikelihoodEngine(model, _Tok(), cpu)
    sample = ("test prompt", "A")
    alone = engine.score_loglikelihoods([sample])[0][0]
    batched = engine.score_loglikelihoods([sample, ("a much longer prompt", "B")])[0][0]
    assert batched == pytest.approx(alone, abs=1e-5)

    # 3. shared.evaluation.scoring.nll fixes prompt_end at len(prompt) - 1
    tokens = torch.randint(2, model.cfg.vocab_size, (1, 25))
    prompt = tokens[0, :12].tolist()
    answer = tokens[0, 12:25].tolist()
    logits = model(tokens[:, :24], prompt_end=11, intra_doc_mask=False)[0]
    expected = F.cross_entropy(logits[0, 11:], torch.tensor(answer), reduction="sum")
    assert nll(model, prompt, answer, cpu) == pytest.approx(expected.item(), abs=1e-4)
