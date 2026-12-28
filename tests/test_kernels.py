"""Verify kernel registry dispatch, rmsnorm_gate parity, and dashboard JSONL reader."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from hula.dashboard import list_runs, load_run_payload
from hula.kernels import get_op, list_custom_kernels, register_custom_kernel
from hula.kernels.reference import rmsnorm_gate_ref
from hula.kernels.verify import verify_rmsnorm_gate
from hula.telemetry import TelemetryLogger


def test_rmsnorm_gate_parity():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    verify_rmsnorm_gate("torch", dev)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for custom CUDA kernel")
def test_rmsnorm_gate_custom_cuda_parity():
    verify_rmsnorm_gate("custom", "cuda")


def test_custom_kernel_registration():
    from shared.kernels import registry

    prev = registry._CUSTOM_OPS.get("rmsnorm_gate")
    try:
        register_custom_kernel("rmsnorm_gate", rmsnorm_gate_ref)
        assert "rmsnorm_gate" in list_custom_kernels()
        fn = get_op("rmsnorm_gate", "custom")
        assert fn is rmsnorm_gate_ref
    finally:
        if prev is not None:
            registry._CUSTOM_OPS["rmsnorm_gate"] = prev
        else:
            registry._CUSTOM_OPS.pop("rmsnorm_gate", None)


def test_telemetry_and_dashboard_loader(tmp_path: Path):
    run_dir = tmp_path / "pilot_stage2a"
    logger = TelemetryLogger(run_dir, config_dict={"stage": "stage2a", "total_steps": 100, "model": {"mode": "two_pass_gated"}})
    logger.log_step({"step": 1, "train_loss": 8.5, "tokens_seen": 131072, "cumulative_flops": 5e13})
    logger.log_eval({"step": 1, "pointer_grid": {"128": {"2": 0.5, "4": 0.25}}})
    logger.close()

    # Also verify nested multi-model run layout (runs/<arch>/<run_name>)
    pl_dir = tmp_path / "probeloop50" / "pilot_probe_20M"
    logger2 = TelemetryLogger(pl_dir, config_dict={"arch": "probeloop50", "stage": "probe", "total_steps": 153, "model": {"mode": "probe"}})
    logger2.log_step({"step": 1, "n_rounds": 3, "train_loss": 7.9, "tokens_seen": 131072, "cumulative_flops": 1.8e14})
    logger2.close()

    runs = list_runs(tmp_path)
    by_name = {r["name"]: r for r in runs}
    assert "pilot_stage2a" in by_name and by_name["pilot_stage2a"]["arch"] == "loop30"
    assert "probeloop50/pilot_probe_20M" in by_name and by_name["probeloop50/pilot_probe_20M"]["arch"] == "probeloop50"

    payload = load_run_payload(tmp_path, "pilot_stage2a")
    assert payload is not None
    assert len(payload["metrics"]) == 1
    assert len(payload["evals"]) == 1

    payload2 = load_run_payload(tmp_path, "probeloop50/pilot_probe_20M")
    assert payload2 is not None and payload2["config"]["arch"] == "probeloop50"
    assert len(payload2["metrics"]) == 1


def test_stratified_dataloader_and_disjoint_stage_blocks(tmp_path: Path):
    import json
    import numpy as np
    from hula.data import MultiDomainDataLoader

    # Create tiny uint16 shards for prose/code/synth with unique domain-tagged token ranges
    seq_len = 16
    for dom, base in (("prose", 100), ("code", 2000), ("synth", 5000)):
        d = tmp_path / dom / "train"
        d.mkdir(parents=True)
        # 200 distinct blocks where every block i has value base + i
        arr = np.repeat(np.arange(base, base + 200, dtype=np.uint16), seq_len)
        arr = np.append(arr, np.uint16(base))
        arr.tofile(d / f"{dom}_0000.bin")
        (d / "manifest.json").write_text(json.dumps({"shards": [{"file": f"{dom}_0000.bin", "tokens": len(arr)}]}))

    # 1. Exact 19/10/3 stratification per 32-sequence global batch
    dl1 = MultiDomainDataLoader(tmp_path, seq_len=seq_len, micro_batch_size=4, global_batch_seqs=32, token_offset=0, seed=42)
    counts = {"prose": 0, "code": 0, "synth": 0}
    stage1_blocks = set()
    for _ in range(8):  # 8 * 4 = 32 sequences = 1 global batch
        x, _ = dl1.next_batch(device="cpu")
        for row in x:
            v = int(row[0].item())
            stage1_blocks.add(v)
            if v < 2000:
                counts["prose"] += 1
            elif v < 5000:
                counts["code"] += 1
            else:
                counts["synth"] += 1
    assert counts == {"prose": 19, "code": 10, "synth": 3}, f"Expected exact 19/10/3 split, got {counts}"

    # 2. Stage 2 starting at offset = 32 * seq_len sees strictly disjoint blocks from Stage 1
    dl2 = MultiDomainDataLoader(tmp_path, seq_len=seq_len, micro_batch_size=4, global_batch_seqs=32, token_offset=32 * seq_len, seed=42)
    stage2_blocks = set()
    for _ in range(8):
        x, _ = dl2.next_batch(device="cpu")
        for row in x:
            stage2_blocks.add(int(row[0].item()))
    assert stage1_blocks.isdisjoint(stage2_blocks), "Stage 2 overlapped Stage 1 blocks!"
