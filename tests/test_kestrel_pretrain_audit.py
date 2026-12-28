"""Small CPU fixtures for the v2 schedule audit, independent of popos data."""

import json

import numpy as np
import pytest

from models.kestrel25.config import Kestrel25TrainConfig
from scripts.audit_kestrel_pretrain import _pool_docs, pool_overlap, replay
from scripts.clean_kestrel_validation import write_split
from scripts.generate_prontoqa_pretrain import generate_pretrain_prontoqa
from scripts.prepare_kestrel_data import lua_code, trace_windows
from scripts.prepare_trapdoor_data import _iter_jsonl
from shared.data import DomainShardStream


def write_pool(path, shards, **extra):
    path.mkdir(parents=True)
    manifest = dict(
        dtype="uint16",
        vocab_size=8192,
        eos_id=1,
        total_tokens=sum(map(len, shards)),
        shards=[],
        **extra,
    )
    for i, tokens in enumerate(shards):
        name = f"{i}.bin"
        np.asarray(tokens, dtype=np.uint16).tofile(path / name)
        manifest["shards"].append({"file": name, "tokens": len(tokens)})
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_exact_overlap_includes_shard_edges_and_excludes_partial_docs(tmp_path):
    path = tmp_path / "prose"
    write_pool(path / "train", [[7] * 11, [7] * 9 + [1] + [8] * 28])
    write_pool(path / "val", [[7] * 20 + [1] + [8] * 28 + [1]])
    cfg = Kestrel25TrainConfig(
        data_dir=str(tmp_path),
        data_mix="v2_1b",
        seq_len=16,
        domain_weights={"prose": 1},
    )
    for n in (0, 3):
        res = pool_overlap(cfg, {"prose/train": {"rows": n, "capacity_rows": 3}})
        assert res["distinct_validation_docs_16plus"] == {"prose": 2}
        assert len(res["matches"]) == 1
        assert res["matches"][0]["distinct_docs"] == 1
        assert res["matches"][0]["touching_fixed_validation_rows"] == 1
        assert res["matches"][0]["covered_by_drawn_blocks"] == int(n > 0)


def test_binpack_does_not_include_padding_or_short_docs(tmp_path):
    write_pool(
        tmp_path / "packed", [[9] * 15 + [1, 2] + [7] * 16 + [1]], pack_mode="binpack"
    )
    stream = DomainShardStream(tmp_path / "packed", seq_len=16)
    assert list(_pool_docs(stream)) == [
        (np.full(16, 7, dtype=np.uint16).tobytes(), 17, 32)
    ]


def test_whole_doc_cleanup_with_cross_shard_duplicate(tmp_path):
    source, dest = tmp_path / "old", tmp_path / "clean"
    keep = [3] * 2400
    write_pool(
        source, [[4] * 900, [4] * 1280 + [1] + keep + [1] + keep + [1] + [5] * 256]
    )
    excluded = {np.full(2180, 4, dtype=np.uint16).tobytes()}
    assert write_split(source, dest, excluded, set()) == 2
    assert np.fromfile(dest / "tokens.bin", dtype=np.uint16).tolist() == keep + [1]


def test_long_trace_windows_keep_every_target_and_one_eos(tmp_path):
    ids = list(range(3, 43)) + [1]
    roles = [1] * 8 + [2] * 32 + [3]
    windows = list(trace_windows(ids, roles, width=16))
    write_pool(
        tmp_path / "trace",
        [[v for x, _ in windows for v in x]],
        pack_mode="binpack",
        pad_id=2,
        continuations=True,
    )
    stream = DomainShardStream(tmp_path / "trace", seq_len=16)
    assert [d for d, _, _ in _pool_docs(stream)] == [
        np.asarray(ids[:-1], dtype=np.uint16).tobytes()
    ]
    assert [
        (v, r) for x, y in windows for v, r in zip(x[1:], y[1:], strict=True) if r
    ] == list(zip(ids[1:], roles[1:], strict=True))


def test_disjoint_easy_and_full_pairs(tmp_path):
    generate_pretrain_prontoqa(
        tmp_path,
        {1: 12, 2: 16},
        reserve_easy={1: 8, 2: 2},
        sealed_dir=tmp_path / "empty",
    )
    easy, full = [
        {p["pair_id"] for p in _iter_jsonl(tmp_path / f"train_{s}_pairs.jsonl.zst")}
        for s in ("easy", "full")
    ]
    assert len(easy) == 10 and len(full) == 18 and easy.isdisjoint(full)
    assert lua_code("Lua:\nreturn 5\nResult:") == lua_code("return 5\nOutput:")


def test_replay_ramp_cooldown_and_starvation(tmp_path):
    for domain in ("prose", "code"):
        for split in ("train", "val"):
            write_pool(tmp_path / domain / split, [[5] * 16 + [1] + [6] * 16])
    cfg = Kestrel25TrainConfig(
        data_dir=str(tmp_path),
        data_mix="v2_1b",
        seq_len=16,
        micro_batch_size=2,
        initial_batch_tokens=32,
        batch_tokens=64,
        batch_ramp_tokens=64,
        total_tokens=192,
        easy_split_end_tokens=0,
        growth_tokens=64,
        stable_end_tokens=128,
        domain_weights={"prose": 0.95, "code": 0.05},
        cooldown_domain_weights={"prose": 0.5, "code": 0.5},
        val_batches=1,
        ckpt_every=2,
    )
    result = replay(cfg)
    assert result["updates"] == 4
    assert result["scheduled_slots"] == result["valid_targets"] == 192
    assert [phase["rows"]["code"] for phase in result["phases"]] == [0, 0, 2]
    assert result["domains"]["code"]["slots"] == 32
    assert result["domains"]["code"]["ce_share"] == pytest.approx(0.125)
    assert result["checkpoint_cursors"][2] == {"prose": 0, "code": 0}
    assert result["validation"]["prose"]["rows_seen_in_training"] > 0
    cfg.micro_batch_size = 3
    with pytest.raises(ValueError, match="divisible"):
        replay(cfg)
