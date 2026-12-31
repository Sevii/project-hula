"""Independent numerical checks on the Osprey-50M design reference."""

import math

import torch

from scripts.check_osprey50 import CHUNKS, HEADER, TAIL, ChunkRead, budget


def test_routed_attention_matches_expanded_scores():
    """Expand each approximate chunk back to per-token scores, then softmax once."""
    generator = torch.Generator().manual_seed(1729)
    n = 2051  # final chunk is partial
    k, v = torch.randn(2, 1, 4, n, 64, generator=generator).unbind()
    q0, q = torch.randn(2, 8, 64, generator=generator).unbind()
    reader = ChunkRead(k, v)
    reader.attend(q0, True)
    routed = reader.attend(q, False)
    width = math.ceil((n - HEADER - TAIL) / CHUNKS)
    spans = [
        slice(start, min(start + width, n - TAIL))
        for start in range(HEADER, n - TAIL, width)
    ]
    for head in range(8):
        bank = k[0, head // 2]
        old = bank @ q0[head] / 8
        current = bank @ q[head] / 8
        scores = current.clone()
        for span in spans:
            # Non-winning chunks keep the old conditional distribution, with a
            # uniform score shift equal to the mean logit change under old weights.
            delta = current[span] - old[span]
            scores[span] = old[span] + old[span].softmax(0).dot(delta)
        winner = max(spans, key=lambda span: scores[span].logsumexp(0).item())
        scores[winner] = current[winner]
        expected = scores.softmax(0) @ v[0, head // 2]
        torch.testing.assert_close(routed[head], expected, atol=2e-6, rtol=1e-5)
    # Routing another query cannot replace the anchor or keep the winning patch.
    reader.attend(-q, False)
    torch.testing.assert_close(reader.attend(q, False), routed, atol=0, rtol=0)


def test_cache_and_attention_budget():
    assert budget(32768, 12) == (37 * 1024, 389 * 1024, 147488)
    for n, cycles in [(1024, 12), (8192, 6)]:
        _, exact, routed = budget(n, cycles)
        assert exact == routed
