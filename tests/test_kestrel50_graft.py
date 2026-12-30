"""Regression tests for the 300M two-run experiment."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from models.kestrel50.tests.test_model import tiny
from models.mantis50.tests.fixtures import tiny_recipe
from scripts import kestrel50_graft as g
from shared.spectral_graft.cohorts import pack


def test_schedule_and_pair(tmp_path):
    a, b = (g.recipe(tmp_path, arm) for arm in g.ARMS)
    assert replace(a, run_name="Q") == b
    assert "graft300" not in g.Kestrel50TrainConfig.horizons
    assert g.milestones(a)[5952] == 300023808
    assert a.stable_end_tokens == 240_000_000
    assert a.build_depth_schedule().depths == b.build_depth_schedule().depths
    with pytest.raises(ValueError):
        g.recipe(tmp_path, "Qs")


def test_paired_resampling_and_retention():
    docs = [{"domain": d} for d in g.DOMAINS for _ in range(2)]
    ref = {"bpb": 1, "bits": list(range(1, 7))}
    new = {"bpb": 0.98, "bits": [i * 0.98 for i in ref["bits"]]}
    gain = g.interval(docs, ref, new)
    assert gain["ci95_pct"] == pytest.approx([2, 2])
    scores = {c: gain for c in g.COHORTS}
    m = {"weighted_loss": 2.0, "domain_bpb": dict.fromkeys(g.DOMAINS, 1)}
    lua = {"ci95_pp": [-1, 1]}
    assert g.verdict(scores, m, m, lua) == ("promising", [])
    assert g.verdict(scores, m, dict(m, weighted_loss=2.02), lua) == (
        "set aside",
        ["weighted_loss"],
    )
    scores["reserved"] = {"ci95_pct": [-0.5, 0.5]}
    assert g.verdict(scores, m, m, lua) == ("inconclusive", [])
    assert g.verdict(scores, m, m, {"ci95_pp": [-2, -1]}) == ("set aside", ["lua"])


def test_document_scoring():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tok_emb = torch.nn.Embedding(16, 4)

        def forward(self, ids, **kwargs):
            assert kwargs == {
                "cycles": 12,
                "intra_doc_mask": True,
                "use_flex_mask": False,
            }
            assert not self.training
            return (torch.zeros(*ids.shape, 16),)

    tok = SimpleNamespace(
        decode=lambda ids, **k: "".join(chr(65 + i) for i in ids),
        encode=lambda text, **k: SimpleNamespace(ids=[ord(c) - 65 for c in text]),
    )
    x, mask = pack([([4, 5, 6], 2), ([7, 8], 1), ([9, 10, 11], 2)], 8)
    sets = {"all": {"tokens": x, "mask": mask, "bytes": 5}}
    for domain in g.DOMAINS:
        sets[domain] = {"mask": mask if domain == "prose" else torch.zeros_like(mask)}
    docs = g.layout(sets, [], "all", tok)
    m = Model()
    stats = g.score(m, sets["all"], docs)
    assert stats["bits"] == pytest.approx([8, 4, 8])
    assert stats["bpb"] == pytest.approx(4)
    assert m.training


@pytest.fixture
def cpu_config(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, g.PairConfig, tiny())


def test_resume_after_first_update(cpu_config):
    """An initialized run interrupted after one update must be bitwise reproducible."""

    class Probe:
        def __init__(self):
            self.applied = 0
            self.calls = []

        def initialize(self, model):
            self.applied += 1
            with torch.no_grad():
                model.tok_emb.weight[:4, :8].add_(0.002)

        def measure(self, model, loader, schedule, step, seen):
            self.calls.append(
                (
                    step,
                    seen,
                    g.fingerprint(
                        [loader.state_dict(), schedule.state_dict(), loader.rows_used]
                    ),
                )
            )

    a, b = Probe(), Probe()
    cls = g.Kestrel50Transformer
    full = g.run_training(cpu_config, cls, experiment=a)
    cfg = replace(cpu_config, run_name="paired")
    folder = g.run_training(cfg, cls, experiment=b, pause_after=1)
    assert not (folder / "summary.json").exists()
    resumed = replace(cfg, resume_from=str(folder / "ckpt_step_1.pt"))
    g.run_training(resumed, cls, experiment=b)
    assert b.applied == 1
    assert a.calls[1] == b.calls[1] == b.calls[2]
    assert a.calls == b.calls[:2] + b.calls[3:]
    states = [
        g.load_checkpoint(d / "ckpt_final.pt", arch=cls.ARCH) for d in (full, folder)
    ]
    for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
        torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)
