"""Check projected Gemma FFNs, residual shuffling and experiment restrictions."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from scripts import kestrel_bc as bc
from scripts.modal_kestrel_width import FFN_ACTIONS
from scripts.stage_kestrel_ffn import compress, permutation
from shared.spectral_graft.pilot import (
    EMB,
    FFN_ARMS,
    FFN_FORMAT,
    FFN_WEIGHTS,
    install,
    make_patch,
    tensor_hash,
)


def test_projection_does_not_fit_on_held_out_tokens():
    gen = torch.Generator().manual_seed(55)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    weights = {"gate": rand(36, 16), "up": rand(36, 16), "down": rand(16, 36)}
    basis = torch.linalg.qr(rand(16, 8)).Q
    x = rand(80, 16)

    def project(x):
        return compress(weights, basis, x, x @ basis, 60, permutation(8), width=12)

    first, metrics = project(x)
    x[60:] = rand(20, 16)
    second, changed = project(x)
    assert metrics["selected"] == changed["selected"]
    assert len(set(metrics["selected"])) == 12
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert metrics["fit_cosine_on_check_rows"] != changed["fit_cosine_on_check_rows"]


def stub():
    model = torch.nn.Module()
    model.cfg = SimpleNamespace(d_model=512)
    model.base = torch.nn.Module()
    model.base.tok_emb = torch.nn.Embedding(40, 512)
    model.other = torch.nn.Linear(4, 4)
    for name in ("prelude", "sync_core"):
        block = torch.nn.Module()
        setattr(model.base, name, block)
        block.w_gate = torch.nn.Linear(512, 1024, bias=False)
        block.w_up = torch.nn.Linear(512, 1024, bias=False)
        block.w_down = torch.nn.Linear(1024, 512, bias=False)
    return model


def test_shuffle_preserves_ffn_and_breaks_alignment():
    base = stub()
    p = permutation(512)
    mats = {n: torch.randn_like(base.get_parameter(n)) for n in FFN_WEIGHTS}
    pin = {
        "permutation_sha256": tensor_hash(p),
        "matrices": {n: tensor_hash(w) for n, w in mats.items()},
    }
    raw = {"perm": p, "matrices": mats}
    tables = bc.ffn_tables(base, raw, pin)
    assert set(tables["GP"]) == set(FFN_WEIGHTS[:3])
    assert set(tables["GPS"]) == set(tables["GPSs"]) == set(FFN_WEIGHTS)
    x = torch.randn(7, 512)
    for names in [FFN_WEIGHTS[:3], FFN_WEIGHTS[3:]]:

        def evaluate(block, inputs, names=names):
            g, u, d = [block[n] for n in names]
            return (F.silu(inputs @ g.T) * (inputs @ u.T)) @ d.T

        y = evaluate(tables["GPS"], x)
        other = evaluate(tables["GPSs"], x)
        assert not torch.allclose(other, y)
        torch.testing.assert_close(
            other, evaluate(tables["GPS"], x[:, p.argsort()])[:, p]
        )
    embeddings = torch.randn(40, 512)
    for arm in FFN_ARMS:
        model = copy.deepcopy(base)
        with torch.no_grad():
            model.base.tok_emb.weight.copy_(embeddings)
            for n, w in tables[arm].items():
                model.get_parameter(n).copy_(w)
                torch.testing.assert_close(w.norm(), base.get_parameter(n).norm())
        patch = make_patch(model, base, arm, 512)
        assert set(patch["patch"]) == {EMB, *tables[arm]}
        assert patch["patch"][FFN_WEIGHTS[0]].shape == (1024, 512)
        fresh = copy.deepcopy(base)
        install(fresh, patch)
        assert torch.equal(fresh.other.weight, base.other.weight)
        assert all(
            torch.equal(fresh.get_parameter(n), v) for n, v in model.named_parameters()
        )
        with pytest.raises(ValueError, match="full-width"):
            make_patch(model, base, arm, 128)
    with pytest.raises(ValueError, match="permutation"):
        bc.ffn_tables(base, raw | {"perm": torch.arange(512)}, pin)
    mats[FFN_WEIGHTS[0]][0, 0] = float("nan")
    with pytest.raises(ValueError, match="source"):
        bc.ffn_tables(base, raw, pin)


def test_ffn_limits(tmp_path):
    assert FFN_ACTIONS == ("prepare", "GP", "GPS", "GPSs", "compare")
    (tmp_path / "init").mkdir()
    bc.write(tmp_path / "init/manifest.json", {"format": FFN_FORMAT})
    for arm, budget in [("S", 100), ("G512", 100), ("GP", 90), ("GPSs", 300)]:
        with pytest.raises(ValueError, match="three Gemma"):
            bc.train(tmp_path, tmp_path, budget, arm)
