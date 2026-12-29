"""Unit tests for shared.provenance, checkpoint schema/lineage, data manifests, and queue registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from shared.optim import save_checkpoint
from shared.provenance import (
    CKPT_SCHEMA_VERSION,
    DATA_MANIFEST_SCHEMA_VERSION,
    audit_catalog,
    build_data_manifest,
    build_provenance,
    diff_checkpoints,
    extract_tokenizer_sha,
    inspect_artifact,
    sha256_file,
    verify_data_manifest,
    verify_parent_tokenizer,
    write_data_manifest,
)
from shared.provenance import main as provenance_cli
from shared.queue.runner import run_job


class _DummyModel(torch.nn.Module):
    ARCH = "mantis_prime"

    def __init__(self, vocab_size: int = 64):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, 8)
        self.vocab_size = vocab_size


def test_save_checkpoint_embeds_schema_and_lineage(tmp_path, monkeypatch):
    monkeypatch.setenv("HULA_QUEUE_BATCH_ID", "20261228_test_batch")
    monkeypatch.setenv("HULA_QUEUE_JOB_UID", "20261228_test_batch__job1__abc123")
    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text('{"vocab": 64}\n', encoding="utf-8")
    tok_sha = sha256_file(tok_file)

    m = _DummyModel(64)
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    cfg = {
        "model": {"arch": "mantis_prime", "vocab_size": 64, "top_k": 2},
        "train": {"stage": "pilot", "run_name": "pilot_run", "tokenizer_path": str(tok_file)},
    }
    p1 = tmp_path / "pilot" / "ckpt_final.pt"
    save_checkpoint(p1, m, opt, cfg, step=10, tokens_seen=1000, cumulative_flops=1.0, arch="mantis_prime")

    st1 = torch.load(p1, map_location="cpu", weights_only=False)
    assert st1["ckpt_schema_version"] == CKPT_SCHEMA_VERSION
    assert st1["tokenizer_sha256"] == tok_sha
    assert st1["provenance"]["queue_batch_id"] == "20261228_test_batch"
    assert st1["provenance"]["lineage"] == []

    # Child stage inherits parent hash and lineage
    prov2 = build_provenance(
        arch="mantis_prime",
        stage="sft_v1/reasoning",
        recipe="loop_fuel_path_a",
        run_id="pathA_run",
        tokenizer_path=tok_file,
        parent_path=p1,
        parent_state=st1,
    )
    cfg2 = {
        "model": {"arch": "mantis_prime", "vocab_size": 64, "top_k": 4},
        "train": {"stage": "sft_v1/reasoning", "run_name": "pathA_run"},
    }
    p2 = tmp_path / "pathA" / "ckpt_final_ema.pt"
    save_checkpoint(
        p2,
        m,
        opt,
        cfg2,
        step=20,
        tokens_seen=2000,
        cumulative_flops=2.0,
        arch="mantis_prime",
        extra_payload={"is_ema": True},
        provenance=prov2,
    )

    info2 = inspect_artifact(p2)
    assert info2["ckpt_schema_version"] == CKPT_SCHEMA_VERSION
    assert info2["tokenizer_sha256"] == tok_sha
    assert info2["parent"]["sha256"] == sha256_file(p1)
    assert len(info2["lineage"]) == 1
    assert info2["lineage"][0]["stage"] == "pilot"
    assert info2["lineage"][0]["ckpt_sha256"] == sha256_file(p1)

    diff = diff_checkpoints(p1, p2)
    assert diff["model_config_diff"]["top_k"] == {"a": 2, "b": 4}
    assert diff["summary_diff"]["stage"] == {"a": "pilot", "b": "sft_v1/reasoning"}
    assert diff["lineage_depth"] == {"a": 0, "b": 1}


def test_verify_parent_tokenizer_catches_mismatch(tmp_path):
    tok_a = tmp_path / "tok_a.json"
    tok_b = tmp_path / "tok_b.json"
    tok_a.write_text('{"id": "a"}\n', encoding="utf-8")
    tok_b.write_text('{"id": "b"}\n', encoding="utf-8")
    sha_a = sha256_file(tok_a)

    parent_state = {
        "arch": "mantis_raptor",
        "model_config": {"vocab_size": 8192},
        "provenance": {"tokenizer_sha256": sha_a},
    }
    assert extract_tokenizer_sha(parent_state) == sha_a
    assert verify_parent_tokenizer(parent_state, tok_a, vocab_size=8192) == sha_a

    with pytest.raises(ValueError, match="Parent checkpoint tokenizer"):
        verify_parent_tokenizer(parent_state, tok_b, vocab_size=8192)

    with pytest.raises(ValueError, match="vocab_size"):
        verify_parent_tokenizer(parent_state, tok_a, vocab_size=16384)


def test_data_manifest_build_immutability_and_verify(tmp_path):
    tok = tmp_path / "tokenizer.json"
    tok.write_text('{"v": 1}\n', encoding="utf-8")
    ds_dir = tmp_path / "demo_v1"
    ds_dir.mkdir()
    (ds_dir / "train.jsonl").write_text('{"x": 1}\n{"x": 2}\n', encoding="utf-8")
    (ds_dir / "val.jsonl").write_text('{"x": 3}\n', encoding="utf-8")

    manifest = build_data_manifest(
        dataset_id="demo",
        version="v1",
        out_dir=ds_dir,
        file_names=["train.jsonl", "val.jsonl"],
        seed=1729,
        tokenizer_path=tok,
        renderer_version="fmt_v1",
        row_counts={"train.jsonl": 2, "val.jsonl": 1},
    )
    assert manifest["manifest_schema_version"] == DATA_MANIFEST_SCHEMA_VERSION
    assert manifest["files"]["train.jsonl"]["rows"] == 2

    mpath = write_data_manifest(ds_dir, manifest)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_data_manifest(ds_dir, manifest)

    verified = verify_data_manifest(mpath, expected_tokenizer_sha256=sha256_file(tok))
    assert verified["files_verified"] == 2
    assert verified["dataset_id"] == "demo"

    # Tamper with a data file -> verify must fail
    (ds_dir / "val.jsonl").write_text('{"x": 999}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_data_manifest(mpath)


def test_queue_runner_records_artifact_sha_and_registry(tmp_path):
    cwd = tmp_path / "workspace"
    cwd.mkdir()
    artifact = cwd / "runs" / "demo" / "out.json"
    meta_path = cwd / "meta.json"
    code = (
        "import json, os; from pathlib import Path; "
        f"p = Path({str(artifact)!r}); p.parent.mkdir(parents=True, exist_ok=True); "
        "p.write_text(json.dumps({'batch': os.environ.get('HULA_QUEUE_BATCH_ID')}) + '\\n')"
    )
    meta_path.write_text(
        json.dumps(
            {
                "name": "demo_job",
                "job_uid": "20261228_demo__demo_job__0001",
                "batch_id": "20261228_demo",
                "group": "cpu",
                "cwd": str(cwd),
                "run_dir": "runs/demo",
                "artifact": "runs/demo/out.json",
                "cmd": [sys.executable, "-c", code],
            }
        ),
        encoding="utf-8",
    )

    rc = run_job(meta_path, use_inhibit=False)
    assert rc == 0
    assert json.loads(artifact.read_text(encoding="utf-8"))["batch"] == "20261228_demo"

    updated_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert updated_meta["status"] == "done"
    assert updated_meta["artifact_sha256"] == sha256_file(artifact)

    reg_path = cwd / "runs" / "registry.jsonl"
    assert reg_path.is_file()
    entries = [json.loads(line) for line in reg_path.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1
    assert entries[0]["job_uid"] == "20261228_demo__demo_job__0001"
    assert entries[0]["artifact_sha256"] == sha256_file(artifact)


def test_cli_verify_and_audit_real_repo_manifests():
    repo_root = Path(__file__).resolve().parents[1]
    choices_manifest = repo_root / "data/loop_fuel/choices_v1/manifest.json"
    if choices_manifest.is_file():
        res = verify_data_manifest(choices_manifest)
        assert res["files_verified"] >= 1
    maze_manifest = repo_root / "data/loop_fuel/maze_rollouts_v3/manifest.json"
    if maze_manifest.is_file():
        res = verify_data_manifest(maze_manifest)
        assert res["files_verified"] == 1
    catalog = repo_root / "plans/training_curriculum_v1.yaml"
    if catalog.is_file():
        audit = audit_catalog(catalog, root=repo_root)
        assert audit["ok"], f"Catalog hash mismatch: {audit['mismatches']}"
        assert provenance_cli(["audit-catalog", str(catalog)]) == 0
