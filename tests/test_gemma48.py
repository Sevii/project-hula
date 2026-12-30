"""CPU verification suite for Gemma-48M architecture, caches, masks, donor arms, and audit parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from models import load_model_from_ckpt
from models.gemma48 import (
    GEMMA48_COPIED_EMBED_PARAMS,
    GEMMA48_COPIED_TOTAL_PARAMS,
    GEMMA48_DONOR_LAYER_SCALAR,
    GEMMA48_EXACT_PARAMS,
    GEMMA48_MATCHED_VOCAB_ROWS,
    Gemma48ModelConfig,
    Gemma48Transformer,
    build_gemma48_arm,
    load_donor_tensors,
)
from models.gemma48.donor import (
    DEFAULT_DONOR_CACHE,
    DEFAULT_HULA_TOKENIZER,
    DEFAULT_PROBE_AUDIT,
    DEFAULT_QWEN_IDS,
    DONOR_TRAINABLE_KEYS,
)
from models.gemma48.model import compute_doc_position_ids
from shared.bench import profile_model
from shared.evaluation.manifest import fingerprint
from shared.evaluation.scoring import decode, nll
from shared.model_api import evaluation_kwargs, final_hidden
from shared.optim import save_checkpoint
from shared.spectral_graft import prontoqa as qa
from shared.spectral_graft import recipient_eval as ev
from shared.spectral_graft.cohorts import bits_per_byte, pack
from shared.spectral_graft.pilot import inventory, tensor_hash

CPU = torch.device("cpu")


def tiny_cfg(**overrides) -> Gemma48ModelConfig:
    defaults = dict(
        vocab_size=257,
        d_model=24,
        d_ff=48,
        n_q_heads=4,
        n_kv_heads=1,
        head_dim=8,  # q_dim=32 != d_model=24 to exercise explicit projection widths
        sliding_window=8,
        n_passes=4,
        max_seq_len=64,
        init_seed=1729,
    )
    defaults.update(overrides)
    return Gemma48ModelConfig(**defaults)


def test_canonical_budget_kv_flops_and_param_groups() -> None:
    cfg = Gemma48ModelConfig()
    assert cfg.expected_param_count() == GEMMA48_EXACT_PARAMS
    assert cfg.q_dim == 2048 and cfg.kv_dim == 256 and cfg.d_model == 1536
    assert cfg.max_receptive_field == 2045
    assert cfg.persistent_kv_bytes(batch_size=1, dtype_bytes=2) == 2 * 1024 * 1024
    fwd_flops = cfg.forward_flops_per_token(seq_len=2048)
    assert 324e6 < fwd_flops < 326e6

    # Verify parameter count and param_groups on a narrow config (fast) and analytically on full config.
    small_cfg = tiny_cfg()
    model = Gemma48Transformer(small_cfg)
    assert model.count_parameters() == small_cfg.expected_param_count()
    assert "block.layer_scalar" in model.state_dict()
    assert all(name != "block.layer_scalar" for name, _ in model.named_parameters())

    groups = model.param_groups(weight_decay=0.1)
    assert len(groups) == 2
    decay_g, no_decay_g = groups
    assert decay_g["weight_decay"] == 0.1 and no_decay_g["weight_decay"] == 0.0
    assert len(decay_g["params"]) == 7  # Q, K, V, O, gate, up, down only
    # Tied embedding appears exactly once and receives 0 weight decay.
    emb_matches = [
        (g["group"], id(p))
        for g in groups
        for p in g["params"]
        if p is model.tok_emb.weight
    ]
    assert emb_matches == [("no_decay", id(model.tok_emb.weight))]
    assert sum(p.numel() for g in groups for p in g["params"]) == model.count_parameters()


def test_seed_reproducibility_and_fresh_init_scales() -> None:
    m1 = Gemma48Transformer(tiny_cfg(init_seed=1729))
    m2 = Gemma48Transformer(tiny_cfg(init_seed=1729))
    m3 = Gemma48Transformer(tiny_cfg(init_seed=2026))
    assert fingerprint(inventory(m1)) == fingerprint(inventory(m2))
    assert fingerprint(inventory(m1)) != fingerprint(inventory(m3))

    row_norms = m1.tok_emb.weight.norm(dim=-1)
    torch.testing.assert_close(row_norms, torch.ones_like(row_norms), atol=1e-5, rtol=1e-5)
    assert torch.allclose(m1.block.self_attn.q_norm.weight, torch.full((8,), 0.25))
    assert torch.allclose(m1.block.self_attn.k_norm.weight, torch.full((8,), 0.25))
    assert torch.allclose(m1.block.input_layernorm.weight, torch.ones(24))
    assert torch.allclose(m1.final_norm.weight, torch.ones(24))
    assert m1.block.layer_scalar.item() == pytest.approx(1.0)
    assert torch.sigmoid(m1.repeat_gate_logits).tolist() == pytest.approx([0.1, 0.1, 0.1], abs=1e-6)
    assert torch.exp(m1.logit_log_scale).item() == pytest.approx(0.25, abs=1e-6)


def test_compute_doc_position_ids_resets_after_eos() -> None:
    doc_ids = torch.tensor(
        [
            [0, 0, 0, 1, 1, 2, 3, 3],
            [0, 1, 1, 1, 2, 2, 2, 2],
        ]
    )
    pos = compute_doc_position_ids(doc_ids)
    assert pos.tolist() == [
        [0, 1, 2, 0, 1, 0, 0, 1],
        [0, 0, 1, 2, 0, 1, 2, 3],
    ]


@torch.inference_mode()
def test_sliding_window_511_512_513_boundaries_and_multi_pass_reach() -> None:
    """Verify exact 512-token local window (current + 511 prior) and multi-pass receptive field."""
    cfg = tiny_cfg(sliding_window=512, max_seq_len=520, d_model=16, d_ff=32, n_q_heads=2, head_dim=8)
    model = Gemma48Transformer(cfg).eval()
    g = torch.Generator().manual_seed(7)
    seq = torch.randint(3, cfg.vocab_size, (1, 513), generator=g)
    seq_pert0 = seq.clone()
    seq_pert0[0, 0] = (seq_pert0[0, 0] + 1) % (cfg.vocab_size - 3) + 3
    seq_pert1 = seq.clone()
    seq_pert1[0, 1] = (seq_pert1[0, 1] + 1) % (cfg.vocab_size - 3) + 3

    # 1 pass: position 511 sees token 0 (distance 511); position 512 does NOT see token 0 (distance 512),
    # but DOES see token 1 (distance 511).
    out_base = model(seq, passes=1, intra_doc_mask=False, use_flex_mask=False)[0]
    out_p0 = model(seq_pert0, passes=1, intra_doc_mask=False, use_flex_mask=False)[0]
    out_p1 = model(seq_pert1, passes=1, intra_doc_mask=False, use_flex_mask=False)[0]

    assert (out_base[:, 511] - out_p0[:, 511]).abs().max().item() > 1e-6
    assert (out_base[:, 512] - out_p0[:, 512]).abs().max().item() == 0.0
    assert (out_base[:, 512] - out_p1[:, 512]).abs().max().item() > 1e-6

    # 2 passes: token 0 reaches position 512 via 0 -> [1..511] -> 512.
    out2_base = model(seq, passes=2, intra_doc_mask=False, use_flex_mask=False)[0]
    out2_p0 = model(seq_pert0, passes=2, intra_doc_mask=False, use_flex_mask=False)[0]
    assert (out2_base[:, 512] - out2_p0[:, 512]).abs().max().item() > 1e-6


@torch.inference_mode()
def test_packed_document_isolation_and_position_reset() -> None:
    """Perturbing doc 0 must not affect doc 1, and doc 1 must match standalone position-0 scoring."""
    cfg = tiny_cfg(sliding_window=16, max_seq_len=64)
    model = Gemma48Transformer(cfg).eval()
    doc0 = [5, 6, 7, 8, 9, 10, 1]
    doc1 = [20, 21, 22, 23, 24, 25, 26, 27]
    doc0_pert = [50, 51, 52, 53, 54, 55, 1]

    packed = torch.tensor([doc0 + doc1])
    packed_pert = torch.tensor([doc0_pert + doc1])
    standalone = torch.tensor([doc1])

    out_packed = model(packed, intra_doc_mask=True, use_flex_mask=False)[0]
    out_pert = model(packed_pert, intra_doc_mask=True, use_flex_mask=False)[0]
    out_solo = model(standalone, intra_doc_mask=False, use_flex_mask=False)[0]

    # Exact zero cross-document leakage across all 4 passes.
    assert (out_packed[:, len(doc0) :] - out_pert[:, len(doc0) :]).abs().max().item() == 0.0
    # Position IDs reset to 0 after EOS, so doc 1 matches standalone scoring (logits and loss).
    torch.testing.assert_close(out_packed[:, len(doc0) :], out_solo, atol=1e-5, rtol=1e-5)

    # Packed vs standalone cross-entropy loss parity on doc 1, plus BF16 autocast stability.
    packed_loss = F.cross_entropy(
        out_packed[0, len(doc0) : -1].float(), packed[0, len(doc0) + 1 :]
    )
    solo_loss = F.cross_entropy(out_solo[0, :-1].float(), standalone[0, 1:])
    assert packed_loss.item() == pytest.approx(solo_loss.item(), abs=1e-6)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        bf16_logits, bf16_loss, _ = model(
            packed[:, :-1], targets=packed[:, 1:], intra_doc_mask=True, use_flex_mask=False
        )
    assert bf16_logits.dtype == torch.float32
    assert torch.isfinite(bf16_logits).all() and bf16_loss is not None and torch.isfinite(bf16_loss)
    assert bf16_logits.abs().max().item() <= cfg.logit_softcap


@torch.inference_mode()
def test_four_rolling_caches_match_full_forward_across_window_boundaries() -> None:
    """Test cached vs full forward across 511/512/513 boundaries and arbitrary chunk sizes."""
    # 1. Exact 511/512/513 boundary test with real sliding_window=512.
    cfg512 = tiny_cfg(sliding_window=512, max_seq_len=520, d_model=16, d_ff=32, n_q_heads=2, head_dim=8)
    m512 = Gemma48Transformer(cfg512).eval()
    g = torch.Generator().manual_seed(11)
    seq512 = torch.randint(3, cfg512.vocab_size, (1, 516), generator=g)
    full_logits = m512(seq512, passes=4, intra_doc_mask=False, use_flex_mask=False)[0]

    # Prefill 510, then decode 510..515 one token at a time across 511/512/513.
    cache = m512.make_cache(batch_size=1, max_seq_len=520, dtype=torch.float32, device=CPU, passes=4)
    assert len(cache.k) == 4 and len({t.data_ptr() for t in cache.k}) == 4
    parts = [m512(seq512[:, :510], passes=4, cache=cache, use_flex_mask=False)[0]]
    for pos in range(510, 516):
        parts.append(m512(seq512[:, pos : pos + 1], passes=4, cache=cache, use_flex_mask=False)[0])
    cached_logits = torch.cat(parts, dim=1)
    torch.testing.assert_close(cached_logits, full_logits, atol=1e-4, rtol=1e-4)
    assert cache.seq_len == 516
    # All 4 pass caches hold distinct hidden-state KVs.
    assert not torch.equal(cache.k[0], cache.k[1])
    assert not torch.equal(cache.k[2], cache.k[3])

    # Prefill longer than sliding window (514 > 512), then decode 2 more tokens.
    cache_long = m512.make_cache(batch_size=1, max_seq_len=520, dtype=torch.float32, device=CPU, passes=4)
    p0 = m512(seq512[:, :514], passes=4, cache=cache_long, use_flex_mask=False)[0]
    p1 = m512(seq512[:, 514:515], passes=4, cache=cache_long, use_flex_mask=False)[0]
    p2 = m512(seq512[:, 515:516], passes=4, cache=cache_long, use_flex_mask=False)[0]
    torch.testing.assert_close(torch.cat([p0, p1, p2], dim=1), full_logits, atol=1e-4, rtol=1e-4)

    # 2. Multi-chunk batched test with small window (W=8, T=24, B=2).
    cfg8 = tiny_cfg(sliding_window=8, max_seq_len=32)
    m8 = Gemma48Transformer(cfg8).eval()
    seq8 = torch.randint(3, cfg8.vocab_size, (2, 24), generator=g)
    full8 = m8(seq8, passes=4, intra_doc_mask=False, use_flex_mask=False)[0]
    cache8 = m8.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device=CPU, passes=4)
    chunks = []
    cursor = 0
    for step in (5, 6, 1, 7, 1, 4):
        chunks.append(m8(seq8[:, cursor : cursor + step], passes=4, cache=cache8, use_flex_mask=False)[0])
        cursor += step
    torch.testing.assert_close(torch.cat(chunks, dim=1), full8, atol=1e-5, rtol=1e-5)

    # 3. Greedy generate() matches autoregressive uncached decoding.
    prompt = seq8[:, :10]
    gen_cached = m8.generate(prompt, max_new_tokens=8, passes=4, eos_id=1)
    ref_seq = prompt.clone()
    ref_new = []
    for _ in range(8):
        logits = m8(ref_seq, passes=4, intra_doc_mask=False, use_flex_mask=False)[0]
        nxt = logits[:, -1:, :].argmax(dim=-1)
        ref_new.append(nxt)
        ref_seq = torch.cat([ref_seq, nxt], dim=1)
    assert torch.equal(gen_cached, torch.cat(ref_new, dim=1))

    # 4. Cache pass-count mismatch raises cleanly.
    cache2 = m8.make_cache(batch_size=2, max_seq_len=32, dtype=torch.float32, device=CPU, passes=2)
    with pytest.raises(ValueError, match="cache.n_passes"):
        m8(seq8[:, :4], passes=4, cache=cache2)


@torch.inference_mode()
def test_disabling_repeat_passes_reproduces_single_pass_logits() -> None:
    model = Gemma48Transformer(tiny_cfg()).eval()
    x = torch.tensor([[5, 10, 15, 20, 25, 30]])
    logits_1 = model(x, passes=1, intra_doc_mask=False, use_flex_mask=False)[0]
    logits_disabled = model(
        x,
        passes=4,
        gate_override={"mode": "disable_repeat"},
        intra_doc_mask=False,
        use_flex_mask=False,
    )[0]
    assert torch.equal(logits_1, logits_disabled)

    logits_2 = model(x, passes=2, intra_doc_mask=False, use_flex_mask=False)[0]
    logits_4 = model(x, passes=4, intra_doc_mask=False, use_flex_mask=False)[0]
    assert not torch.equal(logits_1, logits_2)
    assert not torch.equal(logits_2, logits_4)


def test_gradients_grad_checkpoint_and_exact_checkpoint_restart(tmp_path: Path) -> None:
    cfg = tiny_cfg(grad_checkpoint_passes=False)
    m_plain = Gemma48Transformer(cfg).train()
    m_ckpt = Gemma48Transformer(tiny_cfg(grad_checkpoint_passes=True)).train()
    m_ckpt.load_state_dict(m_plain.state_dict(), strict=True)

    x = torch.tensor([[4, 5, 6, 1, 7, 8, 9, 10], [11, 12, 13, 14, 15, 1, 16, 17]])
    y = torch.tensor([[5, 6, 1, 7, 8, 9, 10, 11], [12, 13, 14, 15, 1, 16, 17, 18]])

    logits_p, loss_p, diag_p = m_plain(x, targets=y, collect_diagnostics=True, use_flex_mask=False)
    logits_c, loss_c, _ = m_ckpt(x, targets=y, use_flex_mask=False)
    assert loss_p is not None and loss_c is not None and diag_p is not None
    assert len(diag_p["pass_hidden_rms"]) == 4 and len(diag_p["repeat_gates"]) == 3
    assert 0.0 <= diag_p["mean_p_current_token"] <= 1.0
    assert diag_p["mean_entropy_bits"] > 0.0
    torch.testing.assert_close(logits_c, logits_p, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(loss_c, loss_p, atol=1e-5, rtol=1e-5)

    loss_p.backward()
    loss_c.backward()
    for (name, p_plain), (_, p_ckpt) in zip(
        m_plain.named_parameters(), m_ckpt.named_parameters(), strict=True
    ):
        assert p_plain.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p_plain.grad).all(), f"Nonfinite gradient for {name}"
        assert p_plain.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_plain.grad, atol=1e-5, rtol=1e-5)
    assert m_plain.block.layer_scalar.grad is None

    # Exact checkpoint save/load round-trip (including custom non-unit layer_scalar buffer).
    m_plain.zero_grad(set_to_none=True)
    with torch.no_grad():
        m_plain.block.layer_scalar.fill_(GEMMA48_DONOR_LAYER_SCALAR)
    opt = torch.optim.AdamW(m_plain.param_groups(0.1), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
    _, loss0, _ = m_plain(x, targets=y, use_flex_mask=False)
    assert loss0 is not None
    loss0.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    ckpt_path = tmp_path / "gemma48_step1.pt"
    save_checkpoint(
        ckpt_path,
        m_plain,
        opt,
        {"model": cfg.to_dict(), "train": {"run_name": "test_gemma48"}},
        step=1,
        tokens_seen=16,
        cumulative_flops=0.0,
        arch="gemma48",
    )
    loaded, ckpt_meta = load_model_from_ckpt(ckpt_path, CPU)
    assert ckpt_meta["arch"] == "gemma48"
    assert loaded.block.layer_scalar.item() == pytest.approx(GEMMA48_DONOR_LAYER_SCALAR)
    for k, v in m_plain.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v), f"State mismatch on {k}"

    # Verify optimizer restart reproduces step 2 bit-for-bit.
    loaded.train()
    opt2 = torch.optim.AdamW(loaded.param_groups(0.1), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
    opt2.load_state_dict(ckpt_meta["optimizer_state_dict"])
    for m, o in ((m_plain, opt), (loaded, opt2)):
        _, step2_loss, _ = m(x, targets=y, use_flex_mask=False)
        assert step2_loss is not None
        step2_loss.backward()
        o.step()
        o.zero_grad(set_to_none=True)
    for k, v in m_plain.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v), f"Post-resume step mismatch on {k}"


@torch.inference_mode()
def test_shared_evaluators_and_profiler_preserve_softcap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm cohorts.bits_per_byte, recipient_eval, prontoqa, scoring.nll/decode, and profile_model work."""
    cfg = tiny_cfg(vocab_size=257, max_seq_len=1089, sliding_window=16)
    model = Gemma48Transformer(cfg).eval()
    assert evaluation_kwargs(model) == {"passes": 4, "intra_doc_mask": False}

    # Check shared/evaluation/scoring.py nll & decode preserve Gemma's output scale & cap.
    vocab = {s: i for i, s in enumerate(["<|eos|>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.decoder = decoders.ByteLevel()
    prefix, target = [11, 12, 13], [22, 23, 24]
    seq = torch.tensor([prefix + target])
    logits = model(seq, passes=4, intra_doc_mask=False, use_flex_mask=False)[0]
    expected_nll = F.cross_entropy(logits[0, len(prefix) - 1 : -1].float(), torch.tensor(target), reduction="sum")
    assert nll(model, prefix, target, CPU) == pytest.approx(expected_nll.item(), abs=1e-5)

    pred = decode(model, tok, prefix, "synth", CPU)
    expected_ids = []
    for _ in range(24):
        full = model(torch.tensor([prefix + expected_ids]), passes=4, intra_doc_mask=False, use_flex_mask=False)[0]
        expected_ids.append(int(full[0, -1].argmax().item()))
        if expected_ids[-1] == 0:
            break
    assert pred["token_ids"] == expected_ids

    # Check shared/spectral_graft/cohorts.py & recipient_eval.py use native softcapped logits.
    docs = [([6, 7, 8], 2), ([9, 10, 11], 2), ([12, 13, 14], 2)]
    tokens, mask = pack(docs, 16)
    cohort = {"tokens": tokens, "mask": mask, "bytes": 12}
    bpb = bits_per_byte(model, cohort, batch_size=1)
    # Manual check using native logits
    nat_logits = model(tokens[:, :-1], intra_doc_mask=True, use_flex_mask=False)[0]
    valid = mask[:, 1:]
    nat_nll = F.cross_entropy(nat_logits[valid].float(), tokens[:, 1:][valid], reduction="sum").item()
    assert bpb == pytest.approx(nat_nll / (math.log(2) * 12), abs=1e-6)

    monkeypatch.setattr(ev, "DOMAINS", {"prose": (1, 4), "lua_starcoder": (1, 4), "prontoqa": (1, 4)})
    monkeypatch.setattr(ev, "BPB_SHA256", fingerprint([tensor_hash(tokens), tensor_hash(mask), 12]))
    res = ev.score_bpb(model, cohort, forward_kwargs={"passes": 2}, batch_size=1)
    assert math.isfinite(res["prose_code_bpb"]) and math.isfinite(res["legacy_overall_bpb"])

    # Check profile_model respects depth=2 override.
    prof = profile_model(model, CPU, "quick", depth=2)
    assert prof["kv_mib"] == model.make_cache(device=CPU, dtype=torch.float32, passes=2).persistent_bytes() / 2**20
    assert prof["decode_ms"]["1024"] > 0

    # Check final_hidden contract.
    h, _ = final_hidden(model, seq, **evaluation_kwargs(model))
    torch.testing.assert_close(model.project_logits(h), logits, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not (
        DEFAULT_DONOR_CACHE.is_dir()
        and DEFAULT_QWEN_IDS.is_file()
        and DEFAULT_HULA_TOKENIZER.is_file()
        and DEFAULT_PROBE_AUDIT.is_file()
    ),
    reason="Pinned Gemma 4 E2B local donor cache not present",
)
@torch.inference_mode()
def test_full_48m_donor_arms_and_exact_initialization_audit_parity() -> None:
    """Verify full 47,980,548-param S/E/F arms, exact BF16 equality, unmatched tokens, and audit numbers."""
    audit = json.loads(DEFAULT_PROBE_AUDIT.read_text())
    donor = load_donor_tensors(
        DEFAULT_DONOR_CACHE,
        hula_tokenizer_path=DEFAULT_HULA_TOKENIZER,
        qwen_ids_path=DEFAULT_QWEN_IDS,
    )
    tok = Tokenizer.from_file(str(DEFAULT_HULA_TOKENIZER))
    tok.no_padding()
    tok.no_truncation()

    # Build packed 6-prompt audit input (no EOS inserted; explicit doc_ids & position reset).
    seqs = [tok.encode(prompt, add_special_tokens=False).ids for prompt in audit["prompts"]]
    ids = torch.tensor([[i for s in seqs for i in s]], dtype=torch.long)
    doc_ids = torch.tensor([[di for di, s in enumerate(seqs) for _ in s]], dtype=torch.long)
    assert ids.shape == (1, audit["positions"])

    # Also build a prompt containing unmatched Hula token IDs (including special tokens & non-matched rows).
    matched_set = set(donor["hula_ids"].tolist())
    unmatched = [i for i in range(3, 8192) if i not in matched_set][:6]
    unmatched_prompt = torch.tensor([unmatched + seqs[0][:6]], dtype=torch.long)

    arms: dict[str, tuple[Gemma48Transformer, dict]] = {}
    for arm in ("S", "E", "F"):
        model, meta = build_gemma48_arm(arm, donor=donor)
        model.eval()
        arms[arm] = (model, meta)
        assert model.count_parameters() == GEMMA48_EXACT_PARAMS == audit["trainable"]
        assert meta["trainable_params"] == GEMMA48_EXACT_PARAMS

        # Verify exact probe audit metrics for passes 1..4 at default output scale 0.25.
        _, _, diag = model(
            ids,
            passes=4,
            collect_diagnostics=True,
            use_flex_mask=False,
            doc_ids=doc_ids,
        )
        assert diag is not None
        for p_idx in range(1, 5):
            expected_rms = audit["metrics"][arm][str(p_idx)]["hidden_rms"]
            assert diag["pass_hidden_rms"][p_idx - 1] == pytest.approx(expected_rms, abs=1e-5)

        expected_p4 = audit["metrics"][arm]["4"]["0.25"]
        assert diag["mean_p_current_token"] == pytest.approx(
            expected_p4["mean_p_current_token"], abs=1e-5
        )
        assert diag["mean_entropy_bits"] == pytest.approx(
            expected_p4["mean_entropy_bits"], abs=1e-4
        )
        expected_argmax = audit["metrics"][arm]["4"]["argmax_equals_input_count"] / audit["positions"]
        assert diag["argmax_equals_input_frac"] == pytest.approx(expected_argmax, abs=1e-6)

        # Prompt with unmatched tokens produces finite logits.
        u_logits = model(unmatched_prompt, intra_doc_mask=False, use_flex_mask=False)[0]
        assert torch.isfinite(u_logits).all()

    m_s, meta_s = arms["S"]
    m_e, meta_e = arms["E"]
    m_f, meta_f = arms["F"]

    assert meta_s["copied_params"] == 0 and meta_s["changed_tensors"] == []
    assert meta_e["copied_params"] == GEMMA48_COPIED_EMBED_PARAMS
    assert meta_e["matched_rows"] == GEMMA48_MATCHED_VOCAB_ROWS
    assert meta_e["changed_tensors"] == ["tok_emb.weight"]
    assert meta_f["copied_params"] == GEMMA48_COPIED_TOTAL_PARAMS == audit["copied"]
    assert meta_f["layer_scalar"] == GEMMA48_DONOR_LAYER_SCALAR
    assert set(meta_f["changed_tensors"]) == {
        "tok_emb.weight",
        "block.layer_scalar",
        *(f"block.{k}" for k in DONOR_TRAINABLE_KEYS),
    }

    # Verify E and F share exact embeddings; S and E share exact block; all three share exact readout/gates.
    assert torch.equal(m_e.tok_emb.weight, m_f.tok_emb.weight)
    for k in DONOR_TRAINABLE_KEYS:
        assert torch.equal(m_s.state_dict()[f"block.{k}"], m_e.state_dict()[f"block.{k}"])
    for shared_k in ("final_norm.weight", "repeat_gate_logits", "logit_log_scale"):
        assert torch.equal(m_s.state_dict()[shared_k], m_e.state_dict()[shared_k])
        assert torch.equal(m_s.state_dict()[shared_k], m_f.state_dict()[shared_k])
    assert len({meta_s["initial_weights_sha256"], meta_e["initial_weights_sha256"], meta_f["initial_weights_sha256"]}) == 3

    # Verify PrOntoQA scoring helper runs cleanly on a short synthetic pair with real Gemma-48M.
    qa_a = tok.encode("Sam is bright.\nTrue or false: Sam is bright.\nAnswer: True", add_special_tokens=False).ids
    qa_b = tok.encode("Sam is not bright.\nTrue or false: Sam is bright.\nAnswer: False", add_special_tokens=False).ids
    qa_docs = qa.pair_documents([qa_a], [qa_b], tok)
    qa_rows = qa.score_documents(m_f, qa_docs, batch_size=2, forward_kwargs={"passes": 4})
    qa_summary = qa.summarize(qa_docs, qa_rows)
    assert qa_summary["pairs"] == 1 and math.isfinite(qa_summary["balanced_bpb"])
