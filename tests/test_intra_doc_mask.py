"""Unit tests for intra-document attention isolation and Partial-RoPE (Phase 3).

Explicitly tests BOTH B=4, H=8 AND B=8, H=8 to guard against the [B, T, T] head-broadcasting bug!
"""

from __future__ import annotations

import pytest
import torch

from shared.blocks import (
    apply_partial_rope_single,
    build_intra_doc_dense_mask,
    build_rope_cache,
    compute_doc_ids,
    intra_doc_sdpa,
)


def test_compute_doc_ids_edge_cases() -> None:
    eos = 1
    # Doc 0: [5, 6, 1], Doc 1: [7, 1], Doc 2: [1] (empty doc), Doc 3: [8, 9]
    ids = torch.tensor([[5, 6, 1, 7, 1, 1, 8, 9]])
    doc_ids = compute_doc_ids(ids, eos_id=eos)
    assert doc_ids.tolist() == [[0, 0, 0, 1, 1, 2, 3, 3]]


@pytest.mark.parametrize("batch_size,n_q_heads,n_kv_heads", [(4, 8, 4), (8, 8, 4), (8, 8, 8), (2, 6, 2)])
def test_intra_doc_sdpa_broadcast_and_zero_cross_doc_leakage(
    batch_size: int, n_q_heads: int, n_kv_heads: int
) -> None:
    """Perturbing Document 0 must cause EXACT 0.0 change in Document 1 across all (B, H) shapes."""
    torch.manual_seed(42)
    seq_len = 16
    head_dim = 16
    eos_id = 1

    # Pack 2 docs per row: Doc 0 = [0..7] (eos at 7), Doc 1 = [8..15] (eos at 15)
    input_ids = torch.randint(2, 50, (batch_size, seq_len))
    input_ids[:, 7] = eos_id
    input_ids[:, 15] = eos_id

    doc_ids = compute_doc_ids(input_ids, eos_id=eos_id)
    dense_mask = build_intra_doc_dense_mask(doc_ids)
    assert dense_mask.shape == (batch_size, 1, seq_len, seq_len)

    q = torch.randn(batch_size, n_q_heads, seq_len, head_dim)
    k = torch.randn(batch_size, n_kv_heads, seq_len, head_dim)
    v = torch.randn(batch_size, n_kv_heads, seq_len, head_dim)

    out_base = intra_doc_sdpa(q, k, v, dense_mask=dense_mask)
    assert out_base.shape == (batch_size, n_q_heads, seq_len, head_dim)

    # Wildly perturb K and V in Document 0 (positions 0..7)
    k_pert = k.clone()
    v_pert = v.clone()
    k_pert[:, :, :8, :] += 50.0
    v_pert[:, :, :8, :] -= 50.0

    out_pert = intra_doc_sdpa(q, k_pert, v_pert, dense_mask=dense_mask)

    # Document 1 (positions 8..15) MUST be bit-for-bit identical!
    doc1_diff = (out_base[:, :, 8:, :] - out_pert[:, :, 8:, :]).abs().max().item()
    assert doc1_diff == 0.0, f"Cross-document leakage detected for B={batch_size}, H={n_q_heads}: {doc1_diff}"

    # Verify Document 0 WAS affected by perturbing Document 0 (sanity check)
    doc0_diff = (out_base[:, :, :8, :] - out_pert[:, :, :8, :]).abs().max().item()
    assert doc0_diff > 1e-2


def test_intra_doc_cross_attention_burrow_isolation() -> None:
    """Verify read-only Burrow cross-attention (distinct Q vs latched K_mem/V_mem) isolates documents."""
    torch.manual_seed(7)
    b, t, hq, hkv, d = 8, 12, 8, 4, 16
    input_ids = torch.full((b, t), 5, dtype=torch.long)
    input_ids[:, 5] = 1  # Doc 0 ends at 5; Doc 1 starts at 6
    doc_ids = compute_doc_ids(input_ids, eos_id=1)

    q_burrow = torch.randn(b, hq, t, d)
    k_mem = torch.randn(b, hkv, t, d)
    v_mem = torch.randn(b, hkv, t, d)

    out1 = intra_doc_sdpa(q_burrow, k_mem, v_mem, doc_ids=doc_ids)

    k_mem2 = k_mem.clone()
    v_mem2 = v_mem.clone()
    k_mem2[:, :, :6, :] = torch.randn_like(k_mem2[:, :, :6, :]) * 10.0
    v_mem2[:, :, :6, :] = torch.randn_like(v_mem2[:, :, :6, :]) * 10.0

    out2 = intra_doc_sdpa(q_burrow, k_mem2, v_mem2, doc_ids=doc_ids)
    assert (out1[:, :, 6:, :] - out2[:, :, 6:, :]).abs().max().item() == 0.0


def test_partial_rope_leaves_content_dims_invariant() -> None:
    torch.manual_seed(0)
    b, h, t, d = 2, 4, 10, 64
    cos, sin = build_rope_cache(t, d, 10000.0, torch.device("cpu"))
    x = torch.randn(b, h, t, d)
    y = apply_partial_rope_single(x, cos, sin, rotary_dim=32)
    # First 32 dims rotated (changed for t > 0), last 32 dims bit-for-bit untouched (pure Content-NoPE)
    assert torch.equal(x[..., 32:], y[..., 32:])
    assert (x[:, :, 1:, :32] - y[:, :, 1:, :32]).abs().max().item() > 1e-2
    # Norm preserved by orthogonal rotation
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
