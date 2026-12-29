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


def test_profile_trials_preserves_ckpt_c12_only_and_passes_gate_to_selected(monkeypatch):
    cfg = parse_args(["--stage", "pilot", "--run-name", "test", "--pretrain-v2", "--no-grad-ckpt"])
    assert cfg.ckpt_c12_only and not cfg.model.grad_checkpoint_burrow and cfg.micro_batch_size == 4

    seen = []

    def simulate(settings, check_decode, *args, **kwargs):
        seen.append(
            (
                settings.micro_batch_size,
                settings.model.grad_checkpoint_burrow,
                settings.ckpt_c12_only,
                check_decode,
                kwargs,
            )
        )
        return {"micro_batch_size": settings.micro_batch_size}

    monkeypatch.setattr(preflight, "exercise", simulate)
    monkeypatch.setattr(preflight.gc, "collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    preflight.profile_trials(
        cfg,
        None,
        None,
        None,
        None,
        max_depth_updates=20,
        max_depth_cycles=12,
        max_reserved_gib=12.0,
    )
    assert seen == [
        (4, True, False, False, {}),
        (2, True, False, False, {}),
        (
            4,
            False,
            True,
            True,
            {"max_depth_updates": 20, "max_depth_cycles": 12, "max_reserved_gib": 12.0},
        ),
        (2, False, True, False, {}),
    ]


def test_exercise_max_depth_gate_and_reserved_vram_ceiling(monkeypatch):
    cfg = parse_args(["--stage", "pilot", "--run-name", "test", "--pretrain-v2", "--no-grad-ckpt"])

    class DummyModel:
        def __init__(self, *args):
            pass

        def cuda(self):
            return self

        def count_parameters(self):
            return 123

        def eval(self):
            return self

    seen_tokens = []
    seen_cycles = []
    reserved_bytes = [8 * 2**30]

    monkeypatch.setattr(preflight, "training_loader", lambda *a: object())
    monkeypatch.setattr(preflight, "_build_role_weights", lambda *a: {})
    monkeypatch.setattr(preflight, "build_optimizer", lambda *a: object())
    monkeypatch.setattr(preflight, "ModelEMA", lambda *a, **kw: object())
    monkeypatch.setattr(preflight, "validation_data", lambda *a: ({}, None, {"d": [None]}))
    monkeypatch.setattr(preflight, "evaluate_val_losses", lambda *a, **kw: {"loss": 1.0})
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 6 * 2**30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: reserved_bytes[0])
    times = iter(float(i) for i in range(1000))
    monkeypatch.setattr(preflight, "timestamp", lambda: next(times))

    def fake_next_batch(c, loader, seen, device):
        seen_tokens.append(c.current_batch_tokens(seen))
        return object()

    def fake_train_step(c, model, opt, batch, seen, cycles, ema):
        seen_cycles.append(cycles)
        return {"train_loss": 1.0, "grad_norm": 0.5, "cycles": cycles}

    monkeypatch.setattr(preflight, "next_batch", fake_next_batch)
    monkeypatch.setattr(preflight, "train_step", fake_train_step)

    report = preflight.exercise(
        cfg,
        False,
        DummyModel,
        123,
        lambda m: None,
        None,
        max_depth_updates=20,
        max_depth_cycles=12,
        max_reserved_gib=12.0,
    )
    assert seen_cycles == [6, 6, 9, 12] + [12] * 20
    assert seen_tokens == [32_768] * 4 + [65_536] * 20
    assert report["max_depth_gate"]["updates"] == 20
    assert report["max_depth_gate"]["batch_tokens"] == 65_536
    assert report["peak_reserved_mib"] == pytest.approx(8192.0)

    # Exceeding the 12.0 GiB reserved ceiling must fail the gate
    reserved_bytes[0] = int(12.5 * 2**30)
    with pytest.raises(RuntimeError, match="exceeds 12.00 GiB ceiling"):
        preflight.exercise(
            cfg,
            False,
            DummyModel,
            123,
            lambda m: None,
            None,
            max_depth_updates=2,
            max_depth_cycles=12,
            max_reserved_gib=12.0,
        )
