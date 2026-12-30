"""Full-width initialization, document scoring, pairing and width selection."""

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from scripts import kestrel_bc as bc
from scripts import kestrel_width as width
from scripts.modal_kestrel_width import ACTIONS, GEMMA_ACTIONS
from shared.spectral_graft.cohorts import bits_per_byte, document_lengths, pack
from shared.spectral_graft.initialization import rms
from shared.spectral_graft.pilot import install, make_patch


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(d_model=512, eos_id=1)
        self.base = torch.nn.Module()
        self.base.tok_emb = torch.nn.Embedding(48, 512)
        self.other = torch.nn.Linear(12, 12)

    @property
    def tok_emb(self):
        return self.base.tok_emb

    def forward_hidden(self, ids, **kwargs):
        assert kwargs["r_burrow"] == 12
        return (torch.zeros(*ids.shape, 512),)


def test_nested_widths_and_untouched_weights():
    base = Student()
    q = {"ids": torch.arange(10, 40), "fit": 24, "perm": torch.arange(30).roll(1)}
    wide = torch.randn(30, 512)
    q["qwen"] = wide[:, -128:].contiguous()
    w = base.tok_emb.weight.detach()
    tabs = bc.width_tables(w, q, wide)
    original = bc.tables(w, q, 1729)
    for key in ("Q64", "Q"):
        assert torch.equal(tabs[key], original[key])
    for key, k in (("Q256", 256), ("Q512", 512)):
        m = copy.deepcopy(base)
        with torch.no_grad():
            m.tok_emb.weight[:, :k].copy_(tabs[key])
        p = make_patch(m, base, key, k)
        fresh = copy.deepcopy(base)
        install(fresh, p)
        assert torch.equal(m.tok_emb.weight, fresh.tok_emb.weight)
        assert torch.equal(fresh.tok_emb.weight[:10], w[:10])
        assert torch.equal(fresh.tok_emb.weight[40:], w[40:])
        assert torch.equal(fresh.tok_emb.weight[:, k:], w[:, k:])
        torch.testing.assert_close(rms(tabs[key][10:34]), rms(w[10:34, :k]))
        assert torch.equal(fresh.other.weight, base.other.weight)
    wide[0, -1] += 1
    with pytest.raises(ValueError, match="original Qwen"):
        bc.width_tables(w, q, wide)


def test_gemma_uses_one_projection_and_the_archived_mask():
    base = torch.randn(8192, 512)
    q = {"ids": torch.arange(8, 6858), "fit": 5480}
    ids = torch.cat((q["ids"][:5365], q["ids"][5480:6817]))
    wide = torch.randn(len(ids), 512)
    donor = {"ids": ids, "fit": 5365, "wide": wide}
    pin = {
        "donor": "google/gemma-4-E2B",
        "fit": 5365,
        "check": 1337,
        "hula_ids_sha256": bc.tensor_hash(ids),
        "projection_sha256": bc.tensor_hash(wide),
    }
    tables = bc.gemma_tables(base, q, donor, pin)
    unmatched = ~torch.isin(torch.arange(len(base)), ids)
    for name, rank in (("G128", 128), ("G512", 512)):
        assert tables[name].shape == (8192, rank)
        assert torch.equal(tables[name][unmatched], base[unmatched, :rank])
        src = wide[:, -rank:]
        scale = (
            base[ids[:5365], :rank].double().norm() / src[:5365].double().norm()
        ).float()
        assert torch.equal(tables[name][ids], src * scale)
    for bad in ({"ids": ids.roll(1)}, {"fit": 5366}, {"wide": -wide}):
        with pytest.raises(ValueError, match="Wrong Gemma"):
            bc.gemma_tables(base, q, donor | bad, pin)
    with pytest.raises(ValueError, match="Wrong Gemma"):
        bc.gemma_tables(base, q, donor, pin | {"donor": "google/gemma-4-E2B-it"})


def test_gemma_qualification_and_budget(tmp_path):
    assert GEMMA_ACTIONS == ("prepare", "G128", "G512", "compare")
    (tmp_path / "init").mkdir()
    bc.write(tmp_path / "init/manifest.json", {"format": bc.GEMMA_FORMAT})
    for budget, name in ((100, "S"), (90, "G128"), (100, "Q512")):
        with pytest.raises(ValueError, match="two 100M Gemma"):
            bc.train(tmp_path, tmp_path, budget, name)

    lua = {"ci95_pp": [-1, 1]}

    def arm(x):
        return {
            "raw_bpb": x,
            "weighted_loss": x,
            "domain_bpb": dict.fromkeys(bc.DOMAINS, x),
            "document_bits": {d: [x, 2 * x] for d in bc.DOMAINS},
            "lua_vs_reference": lua,
        }

    ref = arm(1.0)
    arms = {"G128": arm(0.99), "G512": arm(0.98)}
    assert width.gemma_decision(ref, arms, lua)["choice"] == "G512"
    negative = {"ci95_pp": [-2, -0.2]}
    assert width.gemma_decision(ref, arms, negative)["choice"] == "G128"
    arms["G512"]["domain_bpb"]["prontoqa"] = 1.005
    assert width.gemma_decision(ref, arms, lua)["choice"] == "G128"
    arms["G128"]["weighted_loss"] = 1.02
    assert width.gemma_decision(ref, arms, lua)["choice"] == "S"
    arms = {"G128": arm(0.99), "G512": arm(0.989)}
    arms["G512"]["document_bits"]["prose"] = [0.5, 2.467]
    assert width.gemma_decision(ref, arms, lua)["choice"] == "G128"


def test_document_partition_matches_bpb():
    toks, mask = pack([([5, 6, 7], 2), ([11, 12], 1), ([5, 8, 9, 10], 3)], 8)
    assert document_lengths(mask) == [2, 1, 3]
    c = {"tokens": toks, "mask": mask, "bytes": 12}
    bits = []
    model = Student()
    score = bits_per_byte(model, c, document_bits=bits)
    assert score == bits_per_byte(model, c)
    assert sum(bits) == pytest.approx(score * 12)
    assert bits == pytest.approx([n * math.log2(48) for n in [2, 1, 3]])
    mask[0] = False
    c["bytes"] = 6
    bits = []
    bits_per_byte(model, c, batch_size=1, document_bits=bits)
    assert len(bits) == 1


def test_decision_and_two_run_limit():
    assert ACTIONS == ("prepare", "Q256", "Q512", "compare")

    def arm(x):
        return {
            "raw_bpb": x,
            "weighted_loss": x,
            "domain_bpb": dict.fromkeys(bc.DOMAINS, x),
            "document_bits": {d: [x, 2 * x] for d in bc.DOMAINS},
            "lua_vs_reference": {"ci95_pp": [-1, 1]},
        }

    ref = arm(1.0)
    arms = {"Q256": arm(0.99), "Q512": arm(0.98)}
    assert width.decision(ref, arms)["choice"] == "Q512"
    arms["Q512"] = arm(0.99)
    assert width.decision(ref, arms)["choice"] == "Q256"
    arms["Q512"]["lua_vs_reference"]["ci95_pp"] = [-2, -1]
    arms["Q256"]["domain_bpb"]["prose"] = 1.02
    assert width.decision(ref, arms)["choice"] == "Q128"
    with pytest.raises(ValueError):
        width.paired_gain(
            ref, arm(0.98) | {"document_bits": {key: [1.0] for key in bc.DOMAINS}}
        )
