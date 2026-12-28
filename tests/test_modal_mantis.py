"""Exercise Modal launch and recovery decisions without allocating a GPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.modal_mantis import latest_raw, should_launch


def volume(*paths):
    return SimpleNamespace(
        listdir=lambda *args, **kwargs: [SimpleNamespace(path=p) for p in paths]
    )


@pytest.mark.parametrize("model", ["mantis_hive", "mantis_raptor"])
def test_run_guard(model):
    data = volume("/MANIFEST.json")
    output = f"{model}/pilot/"
    other = volume("mantis_other/pilot/summary.json")
    assert should_launch(model, "pilot", False, data, other)
    with pytest.raises(FileNotFoundError):
        should_launch(model, "pilot", False, volume(), other)
    with pytest.raises(ValueError):
        should_launch(model, "../pilot", False, data, other)
    partial = volume(output + "ckpt_step_250.pt")
    with pytest.raises(FileExistsError):
        should_launch(model, "pilot", False, data, partial)
    assert should_launch(model, "pilot", True, data, partial)
    for resume in (False, True):
        assert not should_launch(
            model, "pilot", resume, data, volume(output + "summary.json")
        )


def test_raptor_continuation_requires_completed_pilot(monkeypatch):
    from scripts import modal_raptor as launcher

    calls = []
    remote = SimpleNamespace(remote=lambda *args: calls.append(args))
    monkeypatch.setattr(launcher, "continue_raptor", remote)
    monkeypatch.setattr(launcher, "data", volume("/MANIFEST.json"))
    pilot = f"/mantis_raptor/{launcher.RUN_NAME}/"
    raw = pilot + "ckpt_final.pt"
    summary = pilot + "summary.json"
    for files in [(raw,), (summary, pilot + "ckpt_final_ema.pt")]:
        monkeypatch.setattr(launcher, "runs", volume(*files))
        with pytest.raises(FileNotFoundError, match="completed raw Raptor pilot"):
            launcher.main(continue_to_1b=True)
    monkeypatch.setattr(launcher, "runs", volume(raw, summary))
    with pytest.raises(ValueError, match="separate run names"):
        launcher.main(run_name=launcher.RUN_NAME, continue_to_1b=True)
    launcher.main(continue_to_1b=True)
    assert calls == [(launcher.CONTINUATION, False)]


def test_checkpoint_order(tmp_path):
    def add(name):
        path = tmp_path / name
        path.touch()
        return path

    add("ckpt_final_ema.pt")
    assert latest_raw(tmp_path, 1679) is None
    add("ckpt_step_750.pt")
    newer = add("ckpt_step_1500.pt")
    assert latest_raw(tmp_path, 1679) == newer
    stable = add("ckpt_stable.pt")
    assert latest_raw(tmp_path, 1679) == stable
    after = add("ckpt_step_1750.pt")
    assert latest_raw(tmp_path, 1679) == after
    final = add("ckpt_final.pt")
    assert latest_raw(tmp_path, 1679) == final


@pytest.mark.parametrize("model", ["mantis_hive", "mantis_raptor"])
def test_modal_pilot_matches_queue(model, monkeypatch, tmp_path):
    import modal
    import torch

    from models.mantis50 import training
    from models.trapdoor24.kernels import verify
    from scripts.modal_mantis import train_worker
    from shared.queue.manifest import load_manifest

    if model == "mantis_raptor":
        from models.mantis_raptor.model import MantisRaptorTransformer as cls
        from models.mantis_raptor.train import parse_args

        gpu = "L40S"
    else:
        from models.mantis_hive.model import MantisHiveTransformer as cls
        from models.mantis_hive.train import parse_args

        gpu = "H100"

    manifest = (
        Path(__file__).resolve().parents[1] / "queues" / f"{model}_pilot_100m.yaml"
    )
    (job,) = load_manifest(manifest).jobs
    expected = parse_args([*job.cmd[3:], "--data-dir", "/tmp/shards_8k_kestrel_v3"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "local")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: f"NVIDIA {gpu}")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(verify, "verify_sinkhorn_extremes", lambda device: None)
    monkeypatch.setattr("shutil.copytree", lambda *args, **kwargs: None)
    events = []

    def train(cfg, model_cls, *, retry_nonfinite):
        assert model_cls is cls and cfg == expected and retry_nonfinite
        events.append("train")
        directory = Path(cfg.runs_dir) / cfg.run_name
        directory.mkdir(parents=True)
        (directory / "summary.json").write_text(
            '{"tokens_seen": 100007936, "ema_final_val": {"val_loss": 2.0}}'
        )

    monkeypatch.setattr(training, "run_training", train)
    kwargs = {
        "model_cls": cls,
        "parse_args": parse_args,
        "expected_gpu": gpu,
        "runs": SimpleNamespace(commit=lambda: events.append("commit")),
        "check_model": lambda cfg: events.append("check"),
    }
    with pytest.raises(FileNotFoundError):
        train_worker(job.name, True, **kwargs)
    assert train_worker(job.name, False, **kwargs) == job.artifact
    assert events == ["check", "train", "commit"]
