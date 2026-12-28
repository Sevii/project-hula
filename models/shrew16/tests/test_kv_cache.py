"""Verify full-sequence forward matches prefill + token-by-token KV decode and lossless self-speculative drafting."""

from __future__ import annotations

import pytest
import torch

from models.shrew16.config import Shrew16KVPolicy, Shrew16ModelConfig
from models.shrew16.eval import self_speculative_generate
from models.shrew16.model import Shrew16Transformer
from shared.eval_harness import greedy_generate


def _tiny_cfg(kv_policy: Shrew16KVPolicy = "per_loop") -> Shrew16ModelConfig:
    return Shrew16ModelConfig(
        vocab_size=256,
        d_model=64,
        d_ff=128,
        d_expert=32,
        n_routed_experts=8,
        top_k=2,
        anchor_bottleneck=16,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=32,
        max_seq_len=64,
        kv_policy=kv_policy,
    )


@pytest.mark.parametrize("n_passes", [1, 2, 4, 6])
@pytest.mark.parametrize("kv_policy", ["per_loop", "loop1_shared"])
def test_kv_cache_matches_full_sequence(n_passes: int, kv_policy: Shrew16KVPolicy):
    torch.manual_seed(7)
    cfg = _tiny_cfg(kv_policy=kv_policy)
    model = Shrew16Transformer(cfg).eval()
    seq = torch.randint(0, 256, (1, 18))

    with torch.no_grad():
        full_logits, _, _ = model(seq, n_passes=n_passes, kv_policy=kv_policy)
        assert full_logits is not None

        cache = model.make_cache(
            batch_size=1, max_seq_len=64, dtype=torch.float32, device="cpu", n_passes=n_passes, kv_policy=kv_policy
        )
        prefill_logits, _, _ = model(seq[:, :10], n_passes=n_passes, cache=cache, kv_policy=kv_policy)
        assert prefill_logits is not None
        torch.testing.assert_close(prefill_logits, full_logits[:, :10, :], atol=1e-5, rtol=1e-5)

        for pos in range(10, 18):
            step_logits, _, _ = model(seq[:, pos : pos + 1], n_passes=n_passes, cache=cache, kv_policy=kv_policy)
            assert step_logits is not None
            torch.testing.assert_close(step_logits, full_logits[:, pos : pos + 1, :], atol=1e-5, rtol=1e-5)


def test_moe_single_token_fast_path_matches_grouped_path():
    torch.manual_seed(3)
    cfg = _tiny_cfg()
    model = Shrew16Transformer(cfg).eval()
    moe = model.core_blocks[0].moe
    z = torch.randn(1, 1, cfg.d_model)
    delta = torch.randn(1, 1, cfg.d_model)

    with torch.no_grad():
        y1, idx1, w1 = moe(z, delta)
        # Repeat to N=2 so _dispatch_routed takes the token-grouped path instead of the N==1 fast path
        y2, idx2, w2 = moe(z.repeat(2, 1, 1), delta.repeat(2, 1, 1))
    assert torch.equal(idx1, idx2[:1])
    torch.testing.assert_close(w1, w2[:1], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(y1, y2[:1], atol=1e-5, rtol=1e-5)


def test_self_speculative_matches_greedy_exact():
    torch.manual_seed(23)
    cfg = _tiny_cfg()
    model = Shrew16Transformer(cfg).eval()
    prompt = [1, 17, 42, 99, 5, 88]

    greedy_ids = greedy_generate(
        model, prompt, max_new_tokens=16, eos_id=2, device=torch.device("cpu"), forward_kwargs={"n_passes": 6}
    )
    spec_ids, stats = self_speculative_generate(
        model, prompt, max_new_tokens=16, eos_id=2, device=torch.device("cpu"), draft_passes=1, verify_passes=6, gamma=4
    )
    assert spec_ids == greedy_ids
    assert stats["tokens_generated"] == float(len(greedy_ids))
