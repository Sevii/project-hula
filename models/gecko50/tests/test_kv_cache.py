"""Verify full-sequence forward matches prefill + token-by-token KV-cached decode across pass counts."""

from __future__ import annotations

import pytest
import torch

from models.gecko50.config import Gecko50ModelConfig
from models.gecko50.model import Gecko50Transformer
from shared.eval_harness import greedy_generate


@pytest.mark.parametrize("n_passes", [1, 2, 3])
def test_kv_cache_matches_full_sequence(n_passes: int):
    torch.manual_seed(7)
    cfg = Gecko50ModelConfig(
        vocab_size=256,
        d_model=64,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=2,
        head_dim=32,
        n_stem_blocks=1,
        n_core_blocks=3,
        n_output_blocks=1,
        max_seq_len=32,
    )
    model = Gecko50Transformer(cfg).eval()
    seq = torch.randint(0, 256, (1, 18))

    with torch.no_grad():
        full_logits, _, _ = model(seq, n_passes=n_passes)
        assert full_logits is not None

        cache = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu", n_passes=n_passes)
        prefill_logits, _, _ = model(seq[:, :10], n_passes=n_passes, cache=cache)
        assert prefill_logits is not None
        torch.testing.assert_close(prefill_logits, full_logits[:, :10, :], atol=1e-5, rtol=1e-5)

        for pos in range(10, 18):
            step_logits, _, _ = model(seq[:, pos : pos + 1], n_passes=n_passes, cache=cache)
            assert step_logits is not None
            torch.testing.assert_close(step_logits, full_logits[:, pos : pos + 1, :], atol=1e-5, rtol=1e-5)


def test_greedy_generate_works_for_1p_and_2p():
    torch.manual_seed(11)
    cfg = Gecko50ModelConfig(
        vocab_size=256, d_model=64, d_ff=128, n_q_heads=2, n_kv_heads=2, head_dim=32, n_core_blocks=2, max_seq_len=32
    )
    model = Gecko50Transformer(cfg).eval()
    for p in (1, 2):
        out = greedy_generate(model, [1, 5, 9, 12], max_new_tokens=6, eos_id=2, device=torch.device("cpu"), forward_kwargs={"n_passes": p})
        assert len(out) <= 6
