"""V3 schedule, sampling, validation isolation and end-to-end recovery on CPU."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import models.kestrel25.train as trainer
from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.data import (
    budget_plan,
    file_sha,
    training_loader,
    validation_data,
    validation_kind,
    verify_manifest,
)
from models.kestrel25.recovery import load_checkpoint
from models.kestrel25.tests.test_kestrel25 import _tiny_cfg
from shared.data import cumulative_counts


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tok = Path("data/lua_sft/tokenizer.json")
    tok.parent.mkdir(parents=True)
    tok.write_text("{}")
    root = tmp_path / "pools"
    rng = np.random.default_rng(20)
    for name in ("prose", "prontoqa"):
        for split in ("train", "val", "train_easy"):
            if split == "train_easy" and name == "prose":
                continue
            path = root / name / split
            path.mkdir(parents=True)
            paired = name == "prontoqa"
            if paired:
                (path / "paired_manifest.json").write_text("{}")
            for sub in ["twin_a", "twin_b"] if paired else [""]:
                f = path / sub
                f.mkdir(exist_ok=True)
                tokens = rng.integers(3, 126, size=64 * 8 + 1, dtype=np.uint16)
                tokens.tofile(f / "tokens.bin")
                (f / "manifest.json").write_text(
                    json.dumps(
                        {"shards": [{"file": "tokens.bin", "tokens": len(tokens)}]}
                    )
                )
    manifest = {
        "recipe": "kestrel_v3",
        "tokenizer_sha256": file_sha(tok),
        "sha256": {
            p.relative_to(root).as_posix(): file_sha(p)
            for p in root.rglob("*")
            if p.is_file()
        },
        "validation_blocks": {"prontoqa": [1, 7], "prose": [0, 6, 4, 8]},
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    return Kestrel25TrainConfig(
        model=_tiny_cfg(),
        data_dir=str(root),
        runs_dir=str(tmp_path / "runs"),
        run_name="base",
        device="cpu",
        compile_model=False,
        seq_len=8,
        micro_batch_size=2,
        initial_batch_tokens=32,
        batch_tokens=64,
        batch_ramp_tokens=128,
        warmup_tokens=32,
        growth_tokens=192,
        stable_end_tokens=256,
        total_tokens=384,
        easy_split_end_tokens=64,
        domain_weights={"prose": 0.77, "prontoqa": 0.23},
        cooldown_domain_weights={"prose": 0.43, "prontoqa": 0.57},
        log_every=1,
        val_every=0,
        val_batches=1,
        ckpt_every=1,
    )


def test_production_quotas_and_checkpoints():
    cfg = Kestrel25TrainConfig()
    seen = 0
    debt = {}
    kinds = Counter()
    for i in range(1, 19838):
        weights = (
            cfg.domain_weights
            if seen < cfg.stable_end_tokens
            else cfg.cooldown_domain_weights
        )
        size = cfg.current_batch_tokens(seen)
        paired = {"prontoqa", "lua_exec_pairs"}
        counts = cumulative_counts(weights, paired, size // cfg.seq_len, debt)
        assert sum(counts.values()) == size // cfg.seq_len
        assert all(counts[d] % 2 == 0 for d in paired)
        if seen < cfg.stable_end_tokens:
            assert counts["openfrontier"] == 0
        assert max(abs(x) for x in debt.values()) < 2
        kind = validation_kind(cfg, i, 19837, seen, seen + size)
        if kind:
            kinds[kind] += 1
        if i in (6104, 9156, 14497, 16786, 19837):
            assert kind == "full"
        seen += size
    assert kinds == {"full": 12, "quick": 11, "growth": 1}
    assert seen == 1_000_013_824


def test_one_pass_preflight_and_runtime(tiny):
    large = replace(tiny, total_tokens=4096)
    with pytest.raises(ValueError, match="Repetition budget"):
        budget_plan(large)
    loader = training_loader(tiny, {})
    for _ in range(30):
        try:
            loader.next_step_batch()
        except RuntimeError as exc:
            assert "Repetition budget" in str(exc)
            assert all(r <= 128 for r in loader.rows_used.values())
            break
    else:
        pytest.fail("No repetition guard")


def test_pilot_validation_is_reduced():
    cfg = Kestrel25TrainConfig()
    cfg.apply_pilot_scale(0.1)
    schedule = cfg.build_depth_schedule()
    counts = Counter()
    seen = 0
    small = 0
    for i in range(1, len(schedule) + 1):
        current = seen + cfg.current_batch_tokens(seen)
        small += int(seen < cfg.batch_ramp_tokens)
        counts[validation_kind(cfg, i, len(schedule), seen, current)] += 1
        seen = current
    assert small == 916 and seen == 100_007_936
    assert counts["full"] == 6 and counts["quick"] == 5 and counts["growth"] == 1


def test_pinned_cohort_and_hashes(tiny):
    verify_manifest(tiny)
    _, _, a = validation_data(tiny, "cpu")
    _, _, b = validation_data(replace(tiny, micro_batch_size=4), "cpu")
    for d in a:
        assert len(a[d]) == 1
        assert torch.equal(a[d][0][0], b[d][0][0])
        assert len(a[d][0][0].unique(dim=0)) == 4
    file = Path(tiny.data_dir) / "prose/val/tokens.bin"
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed data"):
        verify_manifest(tiny)


def assert_identical(a, b):
    left = load_checkpoint(a / "ckpt_final.pt")
    right = load_checkpoint(b / "ckpt_final.pt")
    for k in (
        "model_state_dict",
        "optimizer_state_dict",
        "ema_state",
    ):
        torch.testing.assert_close(left[k], right[k], rtol=0, atol=0)
    for k in (
        "loader_state",
        "schedule_state",
        "curriculum_state",
        "step",
        "tokens_seen",
        "cumulative_flops",
    ):
        assert left[k] == right[k]
    torch.testing.assert_close(
        left["rng_state"]["torch_cpu"], right["rng_state"]["torch_cpu"], rtol=0, atol=0
    )
    assert (
        json.loads((a / "summary.json").read_text())["ema_final_val"]
        == json.loads((b / "summary.json").read_text())["ema_final_val"]
    )


def test_resume_across_boundaries(tiny):
    run = trainer.run_training(tiny)
    with pytest.raises(FileExistsError):
        trainer.run_training(tiny)
    with pytest.raises(ValueError, match="raw Kestrel"):
        load_checkpoint(run / "ckpt_final_ema.pt")
    with pytest.raises(ValueError, match="settings"):
        trainer.run_training(
            replace(
                tiny,
                seed=3,
                run_name="invalid",
                resume_from=str(run / "ckpt_step_2.pt"),
            )
        )
    assert {
        d: pool["rows"] for d, pool in budget_plan(tiny).items()
    } == load_checkpoint(run / "ckpt_final.pt")["loader_state"]["rows_used"]
    for name in ("step_2", "step_4", "step_5", "stable", "step_7", "final"):
        path = run / f"ckpt_{name}.pt"
        config = Kestrel25TrainConfig.from_checkpoint(load_checkpoint(path))
        branch = trainer.run_training(
            replace(config, run_name=name, resume_from=str(path))
        )
        assert_identical(run, branch)


def test_interrupted_run_rolls_back_logs(tiny, monkeypatch):
    ref = trainer.run_training(tiny)
    interrupted = replace(tiny, run_name="interrupted", ckpt_every=2)
    saved = trainer.save_checkpoint

    def crash(path, *args, **kw):
        if path.name == "ckpt_step_4.pt":
            raise RuntimeError("simulated interruption")
        saved(path, *args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "save_checkpoint", crash)
        with pytest.raises(RuntimeError, match="simulated"):
            trainer.run_training(interrupted)
    folder = Path(tiny.runs_dir) / interrupted.run_name
    resumed = trainer.run_training(
        replace(interrupted, resume_from=str(folder / "ckpt_step_2.pt"))
    )
    assert_identical(ref, resumed)
    assert [
        json.loads(x)["step"]
        for x in (folder / "metrics.jsonl").read_text().splitlines()
    ] == list(range(1, 9))
    assert list(folder.glob("before-resume-2-*/metrics.jsonl"))


def test_resume_after_final_evaluation_failure(tiny, monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("eval failed")

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "_eval_exits", crash)
        with pytest.raises(RuntimeError, match="eval failed"):
            trainer.run_training(tiny)
    folder = Path(tiny.runs_dir) / tiny.run_name
    raw = folder / "ckpt_final.pt"
    before = file_sha(raw)
    trainer.run_training(replace(tiny, resume_from=str(raw)))
    assert file_sha(raw) == before
    assert (folder / "ckpt_final_ema.pt").exists()
    assert [
        json.loads(line)["step"]
        for line in (folder / "metrics.jsonl").read_text().splitlines()
    ] == list(range(1, 9))
