"""Verify Raptor-Memory parser, parameter budget, zero-gate parity, streaming eviction, and swaps."""

import json
from pathlib import Path

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from models.mantis_raptor_memory import (
    MANTIS_RAPTOR_MEMORY_EXACT_PARAMS,
    RAPTOR_MEMORY_ARCH,
    MantisRaptorMemoryModelConfig,
    MantisRaptorMemoryTransformer,
    MemoryIntervention,
    StreamingMazeEventParser,
    load_from_raptor_donor,
    parse_maze_events,
)
from models.mantis_raptor_memory.fork import main as fork_main
from shared.queue.manifest import load_manifest


def make_char_vocab():
    chars = list("()0123456789, NESW\n")
    stoi = {c: i + 2 for i, c in enumerate(chars)}
    itos = {i + 2: c for i, c in enumerate(chars)}
    return stoi, itos


def encode_maze(text, stoi):
    return [stoi[c] for c in text]


def tiny_cfg(**kwargs):
    return MantisRaptorMemoryModelConfig(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        max_seq_len=160,
        sinkhorn_iters=3,
        **kwargs,
    )


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def test_exact_parameter_budget_cache_bytes_and_param_groups():
    cfg = MantisRaptorMemoryModelConfig()
    net = MantisRaptorMemoryTransformer(cfg)
    assert cfg.memory_param_count() == 131_179
    assert net.count_parameters() == cfg.expected_param_count() == MANTIS_RAPTOR_MEMORY_EXACT_PARAMS == 50_199_771
    cache = net.make_cache(device="cpu", dtype=torch.bfloat16)
    assert cache.persistent_bytes() == 12 * 1024**2
    assert cache.event_buffer_bytes() == 16 * 1024

    groups = net.param_groups(0.1, use_muon=True, core_lr_mult=0.7)
    members = [(id(p), g) for g in groups for p in g["params"]]
    assert sorted(i for i, _ in members) == sorted(map(id, net.parameters()))


def test_parser_chunk_invariance_eos_reset_and_snapshot_rewind():
    stoi, itos = make_char_vocab()
    decode = lambda tok: itos.get(tok, "")
    episode = (
        "(0,0) 0 1 1 0 E\n"
        "(1,0) 0 1 0 1 E\n"
        "(2,0) 0 0 1 1 S\n"
        "(2,1) 1 0 0 0\n"
    )
    ids = encode_maze(episode, stoi)
    full_events = parse_maze_events(ids, decode, eos_id=1)
    assert len(full_events) == 3

    # Token-by-token streaming produces identical spans and boundary positions.
    stream = StreamingMazeEventParser(decode, eos_id=1)
    collected = []
    for tok in ids:
        collected.extend(stream.feed([tok]))
    assert collected == full_events

    # Snapshot + rewind must restore exact event history after branching.
    mid = len(ids) // 2
    p2 = StreamingMazeEventParser(decode, eos_id=1)
    p2.feed(ids[:mid])
    snap = p2.snapshot()
    p2.feed(ids[mid:])
    assert p2.events == full_events
    p2.restore(snap)
    assert len(p2.events) < len(full_events)
    p2.feed(ids[mid:])
    assert p2.events == full_events

    # Packed documents separated by EOS=1 reset episode state cleanly.
    packed = ids + [1] + ids
    packed_events = parse_maze_events(packed, decode, eos_id=1)
    assert len(packed_events) == 6
    assert [e.doc_id for e in packed_events] == [0, 0, 0, 1, 1, 1]


def test_donor_parity_step1_gate_gradients_and_causal_isolation():
    torch.manual_seed(1729)
    stoi, itos = make_char_vocab()
    decode = lambda tok: itos.get(tok, "")
    episode = (
        "(0,0) 0 1 1 0 E\n"
        "(1,0) 0 1 0 1 S\n"
        "(1,1) 1 0 0 0\n"
    )
    ids = torch.tensor([encode_maze(episode, stoi)], dtype=torch.long)

    dcfg = MantisRaptorModelConfig(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        max_seq_len=160,
        sinkhorn_iters=3,
    )
    donor = MantisRaptorTransformer(dcfg).eval()
    ckpt = {
        "arch": donor.ARCH,
        "model_config": dcfg.to_dict(),
        "model_state_dict": donor.state_dict(),
    }
    mem_model, _ = load_from_raptor_donor(ckpt, max_events=64, read_cycles=(2, 5, 8))
    mem_model.eval()

    # Exact donor parity with zero-init gates even when events are parsed.
    with torch.no_grad():
        ref = donor(ids, cycles=9)[0]
        got = mem_model(ids, cycles=9, decode_token=decode)[0]
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    # Step-1 backward must deliver nonzero gradients to every read cycle gate even at g = 0;
    # after one gate step, projections and null keys receive nonzero gradients on step 2.
    mem_model.train()
    mem_model.zero_grad()
    out = mem_model(ids, cycles=9, decode_token=decode)[0]
    out.square().mean().backward()
    assert (mem_model.episodic_memory.cycle_gates.grad.abs() > 0).all()

    with torch.no_grad():
        mem_model.episodic_memory.cycle_gates.sub_(
            0.1 * mem_model.episodic_memory.cycle_gates.grad
        )
    mem_model.zero_grad()
    out2 = mem_model(ids, cycles=9, decode_token=decode)[0]
    out2.square().mean().backward()
    assert mem_model.episodic_memory.w_o.weight.grad.norm() > 0
    assert mem_model.episodic_memory.w_q.weight.grad.norm() > 0
    assert mem_model.episodic_memory.w_k.grad.norm() > 0
    assert mem_model.episodic_memory.w_v.grad.norm() > 0
    assert mem_model.episodic_memory.k_null.grad.norm() > 0

    # Open gates and verify suffix-edit causal isolation.
    with torch.no_grad():
        mem_model.eval()
        mem_model.episodic_memory.cycle_gates.fill_(0.7)
        y = ids.clone()
        y[0, -1] = stoi["W"]
        a = mem_model(ids, cycles=9, decode_token=decode)[0]
        b = mem_model(y, cycles=9, decode_token=decode)[0]
        torch.testing.assert_close(a[:, :-1], b[:, :-1])


@torch.no_grad()
def test_streaming_chunked_eviction_parity_and_swap_intervention():
    torch.manual_seed(1729)
    stoi, itos = make_char_vocab()
    decode = lambda tok: itos.get(tok, "")
    # 5 completed interactions with max_events=3 exercises exact rolling eviction!
    episode = (
        "(0,0) 0 1 1 0 E\n"
        "(1,0) 0 1 0 1 E\n"
        "(2,0) 0 1 1 1 S\n"
        "(2,1) 1 0 1 0 S\n"
        "(2,2) 1 0 0 1 W\n"
        "(1,2) 0 1 0 0\n"
    )
    ids = torch.tensor([encode_maze(episode, stoi)], dtype=torch.long)
    events = parse_maze_events(ids[0].tolist(), decode, eos_id=1)
    assert len(events) == 5

    net = MantisRaptorMemoryTransformer(tiny_cfg(memory_max_events=3)).eval()
    net.episodic_memory.cycle_gates.copy_(torch.tensor([0.8, -0.5, 0.6]))
    net.episodic_memory.recency_slope.copy_(torch.tensor([-0.2, 0.0, -0.1, 0.0]))
    net.episodic_memory.recency_newest.copy_(torch.tensor([0.3, 0.1, 0.2, 0.0]))

    full_logits, _, diag = net(
        ids, cycles=9, events=[events], return_diagnostics=True
    )
    assert 0.0 < diag["memory_null_mass"][2] < 1.0

    # Compare against uneven chunked prefill + single-token decode via MemoryCache!
    cache = net.make_cache(
        batch_size=1, device="cpu", dtype=torch.float32, decode_token=decode
    )
    split1 = len(ids[0]) // 3
    split2 = (2 * len(ids[0])) // 3
    net(ids[:, :split1], cycles=0, cache=cache, prefix_only=True)
    snap = cache.snapshot()
    net(ids[:, split1:split2], cycles=0, cache=cache, prefix_only=True)
    net(ids[:, split2:-1], cycles=0, cache=cache, prefix_only=True)
    assert len(cache.event_k[0]) == 3  # evicted oldest 2 of 5 events
    cached_last = net(ids[:, -1:], cycles=9, cache=cache)[0]
    torch.testing.assert_close(cached_last, full_logits[:, -1:], rtol=1e-5, atol=2e-6)

    # Rewind via snapshot and replay identically.
    cache.restore(snap)
    net(ids[:, split1:-1], cycles=0, cache=cache, prefix_only=True)
    replayed_last = net(ids[:, -1:], cycles=9, cache=cache)[0]
    torch.testing.assert_close(replayed_last, cached_last, rtol=1e-6, atol=1e-6)

    # Causal intervention: closing gates and swapping an eligible event both move logits.
    closed = net(
        ids,
        cycles=9,
        events=[events],
        memory_intervention=MemoryIntervention(close_gates=True),
    )[0]
    assert not torch.allclose(closed[:, -1:], full_logits[:, -1:])

    swap_k = torch.randn(4, 16) * 2.0
    swap_v = torch.randn(4, 16) * 5.0
    swapped = net(
        ids,
        cycles=9,
        events=[events],
        memory_intervention=MemoryIntervention(swap_events={(0, 4): (swap_k, swap_v)}),
    )[0]
    assert not torch.allclose(swapped[:, -1:], full_logits[:, -1:])


def test_fork_cli_registry_and_queue_manifest(tmp_path):
    torch.manual_seed(1729)
    dcfg = MantisRaptorModelConfig(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        max_seq_len=32,
        sinkhorn_iters=3,
    )
    donor = MantisRaptorTransformer(dcfg).eval()
    donor_path = tmp_path / "pathA_ema.pt"
    torch.save(
        {
            "arch": donor.ARCH,
            "model_config": dcfg.to_dict(),
            "model_state_dict": donor.state_dict(),
            "step": 10000,
            "is_ema": True,
        },
        donor_path,
    )
    out_path = tmp_path / "mem_init.pt"
    audit_path = tmp_path / "audit.json"
    fork_main(
        [
            "--donor",
            str(donor_path),
            "--output",
            str(out_path),
            "--audit-json",
            str(audit_path),
        ]
    )
    report = json.loads(audit_path.read_text())
    assert report["arch"] == RAPTOR_MEMORY_ARCH
    assert report["donor_parity"]["fp32_max_abs_diff"] == 0.0
    loaded, state = load_model_from_ckpt(out_path, "cpu")
    assert loaded.ARCH == RAPTOR_MEMORY_ARCH and state["donor_arch"] == "mantis_raptor"

    manifest = load_manifest(
        Path(__file__).parents[3] / "queues" / "mantis_raptor_memory_fork.yaml"
    )
    assert len(manifest.jobs) == 1 and manifest.jobs[0].group == "cpu"
