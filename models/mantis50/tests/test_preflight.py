"""Check the GPU readiness criteria with deterministic CPU substitutes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from models.mantis50 import preflight
from models.mantis_raptor.train import parse_args


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ([0.001] * 8, None),
        ([0.04] + [0.0] * 7, "Cached/full mismatch"),  # only max exceeds limit
        ([0.01] * 8, "Cached/full mismatch"),  # only mean exceeds limit
        ([float("nan")] * 8, "Nonfinite decode"),
    ],
)
def test_decode_checks_cached_logits(monkeypatch, error, expected):
    class Decoder:
        prefix_cycles = 0

        def make_cache(self):
            return SimpleNamespace(seq_len=0, persistent_bytes=lambda: 123)

        def __call__(self, ids, cache=None, **kwargs):
            logits = torch.zeros(*ids.shape, 8)
            if cache is not None:
                cache.seq_len += ids.size(1)
                logits[:, -1] = torch.tensor(error)
            return (logits,)

    monkeypatch.setattr(torch, "randint", lambda *a, **kw: torch.tensor([[2, 3, 4, 5]]))
    monkeypatch.setattr(preflight, "timestamp", iter(range(4)).__next__)
    if expected:
        with pytest.raises(RuntimeError, match=expected):
            preflight.decode(Decoder(), 4)
    else:
        result = preflight.decode(Decoder(), 4)
        assert result["cached_full_max"] == pytest.approx(0.001)


@pytest.mark.parametrize("target", [(4, False), (2, True)])
def test_trial_must_pass_for_requested_configuration(monkeypatch, target):
    cfg = parse_args(["--stage", "pilot", "--run-name", "test"])
    cfg = replace(
        cfg,
        micro_batch_size=target[0],
        model=replace(cfg.model, grad_checkpoint_burrow=target[1]),
    )
    fail = target

    def simulate(settings, check_decode, *args):
        current = (settings.micro_batch_size, settings.model.grad_checkpoint_burrow)
        assert check_decode == (current == target)
        if current == fail:
            raise torch.cuda.OutOfMemoryError()
        return {"settings": current}

    monkeypatch.setattr(preflight, "exercise", simulate)
    monkeypatch.setattr(preflight.gc, "collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(RuntimeError, match="Required pilot configuration"):
        preflight.profile_trials(cfg, None, None, None, None)

    fail = (2, False)
    trials = preflight.profile_trials(cfg, None, None, None, None)
    assert [t["settings"] for t in trials if t["selected"]] == [target]
    assert [t["error"] for t in trials if "error" in t] == ["out of memory"]
