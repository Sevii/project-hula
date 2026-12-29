"""Exercise Modal launch and recovery decisions without allocating a GPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.modal_mantis import latest_raw, should_launch


def volume(*paths):
    return SimpleNamespace(
        listdir=lambda *args, **kwargs: [SimpleNamespace(path=p) for p in paths]
    )


@pytest.mark.parametrize("model", ["mantis_hive", "mantis_raptor", "kestrel50"])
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
    assert latest_raw(tmp_path, 1679, pre_growth_step=1000) is None
    step750 = add("ckpt_step_750.pt")
    assert latest_raw(tmp_path, 1679, pre_growth_step=1000) == step750
    pre_growth = add("ckpt_pre_growth.pt")
    assert latest_raw(tmp_path, 1679, pre_growth_step=1000) == pre_growth
    assert latest_raw(tmp_path, 1679, pre_growth_step=500) == step750
    newer = add("ckpt_step_1500.pt")
    assert latest_raw(tmp_path, 1679, pre_growth_step=1000) == newer
    stable = add("ckpt_stable.pt")
    assert latest_raw(tmp_path, 1679, pre_growth_step=1000) == stable
    after = add("ckpt_step_1750.pt")
    assert latest_raw(tmp_path, 1679, pre_growth_step=1000) == after
    final = add("ckpt_final.pt")
    assert latest_raw(tmp_path, 1679, pre_growth_step=1000) == final


@pytest.mark.parametrize("model", ["mantis_hive", "mantis_raptor", "kestrel50"])
def test_modal_pilot_matches_queue(model, monkeypatch, tmp_path):
    import modal
    import torch

    from models.mantis50 import training
    from models.trapdoor24.kernels import verify
    from scripts.modal_mantis import train_worker
    from shared.queue.manifest import load_manifest

    extra_args = None
    if model == "mantis_raptor":
        from models.mantis_raptor.model import MantisRaptorTransformer as cls
        from models.mantis_raptor.train import parse_args

        gpu = "L40S"
    elif model == "kestrel50":
        from models.kestrel50.model import Kestrel50Transformer as cls
        from models.kestrel50.train import parse_args
        from scripts.modal_kestrel50 import _pilot_extra_args

        gpu = "H100"
        extra_args = _pilot_extra_args(pretrain_v2=True)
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
        "extra_args": extra_args,
        "check_model": lambda cfg: events.append("check"),
    }
    with pytest.raises(FileNotFoundError):
        train_worker(job.name, True, **kwargs)
    assert train_worker(job.name, False, **kwargs) == job.artifact
    assert events == ["check", "train", "commit"]


def test_kestrel50_modal_entrypoints(monkeypatch):
    from scripts import modal_kestrel50 as launcher

    calls = []
    monkeypatch.setattr(
        launcher, "train_pilot", SimpleNamespace(remote=lambda *a: calls.append(("pilot", a)))
    )
    monkeypatch.setattr(
        launcher, "train_1b", SimpleNamespace(remote=lambda *a: calls.append(("fresh_1b", a)))
    )
    monkeypatch.setattr(
        launcher, "extend_1b_to_2b", SimpleNamespace(remote=lambda *a: calls.append(("ext_2b", a)))
    )
    monkeypatch.setattr(
        launcher, "continue_1b", SimpleNamespace(remote=lambda *a: calls.append(("1b", a)))
    )
    monkeypatch.setattr(
        launcher, "train_2b", SimpleNamespace(remote=lambda *a: calls.append(("2b", a)))
    )
    monkeypatch.setattr(launcher, "data", volume("/MANIFEST.json"))
    monkeypatch.setattr(launcher, "runs", volume())

    # Default 100M pilot + mid-refresh arm
    launcher.main()
    launcher.main(mid_refresh=True, ckpt_c12_only=False)
    assert calls[0] == ("pilot", (launcher.RUN_NAME, False, True, False, True))
    assert calls[1] == ("pilot", (launcher.MIDREF_RUN_NAME, False, True, True, False))

    # Fresh 1B -> 800M ckpt_stable.pt -> 2B extension
    launcher.main(fresh_1b=True, ckpt_c12_only=False)
    assert calls[2] == ("fresh_1b", (launcher.RUN_1B, False, True, False, False))

    with pytest.raises(FileNotFoundError, match="ckpt_stable.pt"):
        launcher.main(extend_to_2b=True)
    monkeypatch.setattr(
        launcher, "runs", volume(f"/kestrel50/{launcher.RUN_1B}/ckpt_stable.pt")
    )
    with pytest.raises(ValueError, match="separate run names"):
        launcher.main(run_name=launcher.RUN_1B, extend_to_2b=True)
    launcher.main(extend_to_2b=True)
    assert calls[3] == ("ext_2b", (launcher.EXTEND_2B, False, launcher.RUN_1B))

    # 1B continuation guards (ckpt_final vs ckpt_pre_growth)
    pilot_prefix = f"/kestrel50/{launcher.RUN_NAME}/"
    monkeypatch.setattr(launcher, "runs", volume(pilot_prefix + "ckpt_final.pt"))
    with pytest.raises(FileNotFoundError, match="completed Kestrel-50M pilot"):
        launcher.main(continue_to_1b=True)

    monkeypatch.setattr(
        launcher,
        "runs",
        volume(pilot_prefix + "ckpt_final.pt", pilot_prefix + "summary.json"),
    )
    with pytest.raises(ValueError, match="separate run names"):
        launcher.main(run_name=launcher.RUN_NAME, continue_to_1b=True)
    launcher.main(continue_to_1b=True)
    assert calls[4] == ("1b", (launcher.CONTINUATION, False, launcher.RUN_NAME, False))

    # Pre-growth continuation checks ckpt_pre_growth.pt
    with pytest.raises(FileNotFoundError, match="ckpt_pre_growth.pt"):
        launcher.main(continue_to_1b=True, from_pre_growth=True)
    monkeypatch.setattr(launcher, "runs", volume(pilot_prefix + "ckpt_pre_growth.pt"))
    launcher.main(continue_to_1b=True, from_pre_growth=True)
    assert calls[5] == ("1b", (launcher.CONTINUATION, False, launcher.RUN_NAME, True))

    # 2B full run
    monkeypatch.setattr(launcher, "runs", volume())
    launcher.main(full_2b=True, ckpt_c12_only=False)
    assert calls[6] == ("2b", (launcher.FULL_2B, False, True, False, False))

    with pytest.raises(ValueError, match="at most one"):
        launcher.main(fresh_1b=True, extend_to_2b=True)
