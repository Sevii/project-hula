"""Verify ProbeLoopKVCache prefill+decode parity, immutable core memory C, and shared evaluation compatibility."""

from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from models import load_model_from_ckpt
from models.probeloop50.config import ProbeLoop50ModelConfig, ProbeLoop50TrainConfig
from models.probeloop50.model import ProbeLoop50Transformer, ProbeLoopKVCache
from shared.bench import profile_model
from shared.evaluation.scoring import decode, nll
from shared.optim import save_checkpoint


def _tiny_model(mode: str = "probe") -> ProbeLoop50Transformer:
    torch.manual_seed(77)
    cfg = ProbeLoop50ModelConfig(
        vocab_size=300,
        d_model=32,
        d_ff=64,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=16,
        n_input_blocks=2,
        n_core_blocks=4,
        n_output_blocks=2,
        max_seq_len=128,
        probe_bottleneck=8,
        update_bottleneck=16,
        mode=mode,  # type: ignore[arg-type]
        eval_rounds=4,
        strict_fp32_core=True,
    )
    m = ProbeLoop50Transformer(cfg).eval()
    if m.update_controller is not None:
        with torch.no_grad():
            m.update_controller.fc2.weight.normal_(0.0, 0.15)
    return m


def test_prefill_plus_decode_parity_and_immutable_core_kv():
    """Full T=64 forward must match prefill(32) + 1-by-1 decode(32) in FP32, without mutating cached core KV."""
    model = _tiny_model("probe")
    seq = torch.randint(0, model.cfg.vocab_size, (1, 64))

    with torch.no_grad():
        logits_full, _, _ = model(seq, n_rounds=4)
        assert logits_full is not None

        cache = ProbeLoopKVCache(model.cfg, batch_size=1, max_seq_len=64, dtype=torch.float32, device="cpu")
        logits_pre, _, _ = model(seq[:, :32], cache=cache, n_rounds=4)
        assert logits_pre is not None

        # Snapshot prefix core KV [0..32) — subsequent decode steps must NEVER overwrite prefix memory
        prefix_core_k = [k[:, :, :32, :].clone() for k in cache.core_k]
        prefix_core_v = [v[:, :, :32, :].clone() for v in cache.core_v]

        decoded = [logits_pre]
        for pos in range(32, 64):
            lg, _, _ = model(seq[:, pos : pos + 1], cache=cache, n_rounds=4)
            assert lg is not None
            decoded.append(lg)
        logits_inc = torch.cat(decoded, dim=1)

        for i in range(model.cfg.n_core_blocks):
            assert torch.equal(cache.core_k[i][:, :, :32, :], prefix_core_k[i])
            assert torch.equal(cache.core_v[i][:, :, :32, :], prefix_core_v[i])

    max_diff = (logits_full - logits_inc).abs().max().item()
    assert max_diff < 1e-4, f"Prefill+decode mismatch: max_diff={max_diff:.6f}"


def test_checkpoint_roundtrip_and_shared_eval_integration(tmp_path: Path):
    """Verify ProbeLoop-50M checkpoints load via models.load_model_from_ckpt and work in shared eval/bench."""
    vocab = {s: i for i, s in enumerate(["<|eos|>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    cfg = ProbeLoop50ModelConfig(
        vocab_size=len(vocab),
        d_model=16,
        d_ff=32,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=8,
        n_input_blocks=1,
        n_core_blocks=2,
        n_output_blocks=1,
        max_seq_len=512,
        probe_bottleneck=4,
        update_bottleneck=8,
        mode="probe",
        eval_rounds=2,
        strict_fp32_core=True,
    )
    model = ProbeLoop50Transformer(cfg).eval()
    tcfg = ProbeLoop50TrainConfig(model=cfg)
    opt = torch.optim.AdamW(model.param_groups(0.1), lr=1e-4)
    ckpt_path = tmp_path / "ckpt_final.pt"
    save_checkpoint(ckpt_path, model, opt, tcfg, step=10, tokens_seen=1024, cumulative_flops=1e9, arch="probeloop50")

    loaded, meta = load_model_from_ckpt(ckpt_path, torch.device("cpu"))
    assert loaded.ARCH == "probeloop50"
    assert meta["arch"] == "probeloop50"

    ids = tok.encode("hello ").ids
    pred = decode(loaded, tok, ids, "lambada", torch.device("cpu"))
    assert pred["new_tokens"] >= 1
    score = nll(loaded, ids, tok.encode("world").ids, torch.device("cpu"))
    assert score > 0.0

    # Profile works via shared/bench.py
    prof = profile_model(loaded, torch.device("cpu"), suite="quick")
    assert prof["kv_mib"] > 0.0 and "512" in prof["prefill_ms"]
