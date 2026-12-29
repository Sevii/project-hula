"""Synthetic, offline checks for the public donor screen."""

import json
import math

import pytest
import torch
from torch.nn import functional as F

from scripts import probe_external_grafts as probe
from scripts.fetch_graft_embeddings import SOURCES, locate


def test_tensor_offsets_exclude_header_and_previous_tensor():
    src = SOURCES["ink"]
    size = 2 * math.prod(src.shape)
    entry = {"dtype": "BF16", "shape": src.shape, "data_offsets": [128, 128 + size]}

    def header():
        data = json.dumps({src.tensor: entry}).encode()
        return len(data).to_bytes(8, "little") + data

    h = header()
    assert locate(h + b"extra", src) == (len(h) + 128, size)
    with pytest.raises(ValueError):
        locate(h[:-1], src)
    entry["dtype"] = "F16"
    with pytest.raises(ValueError):
        locate(header(), src)


def test_bf16_row_order_and_length(tmp_path):
    table = torch.tensor([[1, 2.5], [3, -4.0], [6.25, -8]], dtype=torch.bfloat16)
    path = tmp_path / "rows.bf16"
    table.view(torch.uint16).numpy().tofile(path)
    ids = torch.tensor([2, 0])
    assert torch.equal(probe.donor_rows(path, table.shape, ids), table[ids].float())
    with pytest.raises(ValueError):
        probe.donor_rows(path, (3, 3), ids)


def test_exclude_near_zero_vectors_across_all_donors():
    a, b = torch.ones(4, 3), torch.ones(4, 7)
    a[0] = 1e-36
    b[2] = 0
    keep, counts = probe.usable_rows({"a": a, "b": b})
    assert keep.tolist() == [False, True, False, True]
    assert counts == {"a": 1, "b": 1}


def test_fit_does_not_use_check_rows():
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(100, 8, generator=gen)
    y = x[:, [2, 4, 1, 3, 5, 7, 0, 6]]
    n = 80
    projected = probe.features(x, n, rank=8)
    changed = x.clone()
    changed[n:] *= -1
    torch.testing.assert_close(projected[:n], probe.features(changed, n, rank=8)[:n])
    direction, mean = probe.predict(projected, y[:n])
    truth = F.normalize(y[n:], dim=-1) - mean
    assert probe.geometry(direction, truth)["top1_hits"] == 20
    assert probe.geometry(direction.roll(1, 0), truth)["top1_hits"] == 0


def test_sham_is_deranged_and_norm_matched():
    words = ["a", "b", "c", "aa", "bb", "longlong", "muchlonger"]
    perm = probe.shuffle(words)
    lengths = torch.tensor([min(len(p), 8) for p in words])
    ids = torch.arange(len(words))
    assert torch.equal(perm.sort().values, ids)
    assert (perm != ids).all() and torch.equal(lengths[perm], lengths)
    rows = torch.randn(len(words), 32)
    dest = torch.randn_like(rows)
    for pred in (dest, dest[perm]):
        rotated = probe.rotate(rows, pred)
        torch.testing.assert_close(rotated.norm(dim=1), rows.norm(dim=1))
        torch.testing.assert_close(
            F.cosine_similarity(rotated, rows),
            torch.full((len(words),), math.cos(probe.ANGLE)),
        )


def test_intervention_restores_rows_after_failure(monkeypatch):
    model = torch.nn.Module()
    model.tok_emb = torch.nn.Embedding(8, 4)
    original = model.tok_emb.weight.detach().clone()

    def fail(m, seqs):
        assert torch.equal(m.tok_emb.weight[:5], original[:5])
        assert not torch.equal(m.tok_emb.weight[5:], original[5:])
        raise RuntimeError("interrupted")

    monkeypatch.setattr(probe, "forward_loss", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        probe.intervene(model, None, torch.tensor([5, 6, 7]), torch.randn(3, 4))
    assert torch.equal(original, model.tok_emb.weight)


def test_reserve_excludes_duplicate_prefixes_and_special_tokens():
    items = [
        {"group": "code", "prefix": [value] * 65 + [i], "id": i}
        for i, value in enumerate([2, 10, 10, 11, 12, 13])
    ]
    first = probe.select_prefixes(items, ["code"], 2)
    second = probe.select_prefixes(items, ["code"], 2, first)
    assert [p[0] for p in first + second] == [10, 11, 12, 13]
    with pytest.raises(ValueError):
        probe.select_prefixes(items, ["code"], 3, first)


def test_paired_bootstrap_stratifies_prefixes():
    offsets = (
        torch.arange(5, dtype=torch.float64)
        .repeat_interleave(16)[:, None]
        .expand(-1, 64)
    )
    result = probe.paired(offsets, torch.zeros_like(offsets))
    assert result["mean"] == 2.0
    assert result["ci95"] == [2.0, 2.0]
    assert list(result["by_group"].values()) == list(range(5))
