"""Parity and regression tests for Mantis-Raptor-Next throughput optimizations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from maze_loop_fuel import TOKENIZER
from models.mantis_raptor_adaptive import (
    MantisRaptorAdaptiveModelConfig,
    MantisRaptorAdaptiveTransformer,
)
from models.mantis_raptor_asymmetric import (
    MantisRaptorAsymmetricModelConfig,
    MantisRaptorAsymmetricTransformer,
)
from models.mantis_raptor_memory import (
    MantisRaptorMemoryModelConfig,
    MantisRaptorMemoryTransformer,
)
from models.mantis_raptor_memory.parser import EventSpan
from models.mantis_raptor_split import (
    MantisRaptorSplitModelConfig,
    MantisRaptorSplitTransformer,
)
from models.trapdoor24.icot import (
    LoopFuelBatchSampler,
    _encode_icot_example,
    collate_icot_batch,
    collate_preencoded_icot_batch,
)
from scripts.bench_raptor_next_throughput import main as bench_main
from shared.optim import weighted_cross_entropy_sum_and_z_loss
from shared.queue.manifest import load_manifest


def _tiny_base(vocab_size: int) -> dict:
    return {
        "vocab_size": vocab_size,
        "d_model": 32,
        "n_q_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 8,
        "d_ff_prelude": 64,
        "d_ff_sync": 64,
        "d_ff_coda": 64,
        "n_routed_experts": 4,
        "d_expert": 16,
        "mhc_sig_dim": 4,
        "mhc_delta_dim": 8,
        "mhc_hidden_dim": 8,
        "anchor_bottleneck": 8,
        "compare_rank": 8,
        "max_seq_len": 256,
        "sinkhorn_iters": 3,
    }


def _make_model(kind: str, vocab_size: int) -> torch.nn.Module:
    base = _tiny_base(vocab_size)
    if kind == "split":
        m = MantisRaptorSplitTransformer(MantisRaptorSplitModelConfig(**base, split_form="full"))
        with torch.no_grad():
            m.compare.split_write_q.normal_(0.0, 0.2)
            m.compare.split_write_k.normal_(0.0, 0.2)
            m.compare.split_write_bias.normal_(0.0, 0.2)
            m.compare.split_expert_bias.normal_(0.0, 0.2)
        return m
    if kind == "asymmetric":
        return MantisRaptorAsymmetricTransformer(
            MantisRaptorAsymmetricModelConfig(**{**base, "n_routed_experts": 6, "n_compare_experts": 2})
        )
    if kind == "adaptive":
        return MantisRaptorAdaptiveTransformer(MantisRaptorAdaptiveModelConfig(**base))
    if kind == "memory":
        return MantisRaptorMemoryTransformer(
            MantisRaptorMemoryModelConfig(
                **base, memory_max_events=8, memory_n_heads=4, memory_head_dim=4, memory_read_cycles=(2, 4)
            )
        )
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["split", "asymmetric", "adaptive", "memory"])
def test_packed_vs_padded_loss_and_grad_parity(kind: str):
    """Packing Loop-Fuel rows with intra-doc EOS boundaries matches padded loss & gradients."""
    torch.manual_seed(1729)
    tok = Tokenizer.from_file(str(TOKENIZER))
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    items = [
        ("Eval: true and false", ["t1", "t2"], "false", 0),
        ("Eval: true or false", ["t1", "t2"], "true", 0),
        ("Eval: not false", ["t1"], "true", 1),
        ("Eval: not true", ["t1"], "false", 1),
    ]
    encoded = [
        _encode_icot_example(
            tok, p, tr, ans, d, eos_id, 64, w_trace=1.0, w_answer=4.0, w_eos=1.0
        )
        for p, tr, ans, d in items
    ]
    dev = torch.device("cpu")
    xs_pad, ys_pad, ws_pad, vm_pad, _, _, _, intra_pad = collate_preencoded_icot_batch(
        encoded, max_len=64, eos_id=eos_id, pad_id=pad_id, device=dev, pack=False
    )
    xs_pk, ys_pk, ws_pk, vm_pk, _, _, _, intra_pk = collate_preencoded_icot_batch(
        encoded,
        max_len=64,
        eos_id=eos_id,
        pad_id=pad_id,
        device=dev,
        pack=True,
        pack_buckets=(64, 128),
    )
    assert not intra_pad and intra_pk
    assert xs_pk.numel() < xs_pad.numel()

    m_pad = _make_model(kind, tok.get_vocab_size()).train()
    m_pk = _make_model(kind, tok.get_vocab_size()).train()
    m_pk.load_state_dict(m_pad.state_dict())

    def _loss_and_grads(model, xs, ys, ws, vm, use_intra):
        model.zero_grad(set_to_none=True)
        logits, _, _ = model(
            xs, targets=None, cycles=4, intra_doc_mask=use_intra, use_flex_mask=False
        )
        ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
            logits, ys, ws, valid_mask=vm, z_loss_coeff=1e-4
        )
        loss = ce_sum / ws.sum().clamp_min(1e-6) + z_sum / vm.sum().float().clamp_min(1.0)
        loss.backward()
        return loss.detach(), {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }

    loss_pad, grads_pad = _loss_and_grads(m_pad, xs_pad, ys_pad, ws_pad, vm_pad, False)
    loss_pk, grads_pk = _loss_and_grads(m_pk, xs_pk, ys_pk, ws_pk, vm_pk, True)

    torch.testing.assert_close(loss_pk, loss_pad, rtol=1e-4, atol=1e-5)
    assert set(grads_pk) == set(grads_pad)
    for name in grads_pad:
        torch.testing.assert_close(grads_pk[name], grads_pad[name], rtol=1e-3, atol=1e-4)


def test_single_pass_sampler_matches_legacy_collate():
    tok = Tokenizer.from_file(str(TOKENIZER))
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    recs = [
        {
            "family": "bool_expr_tree",
            "a": {"prompt": f"Case {i} A", "trace": ["s1", "s2"], "answer": "true"},
            "b": {"prompt": f"Case {i} B", "trace": ["s1", "s2"], "answer": "false"},
        }
        for i in range(6)
    ]
    s1 = LoopFuelBatchSampler(recs, tok, max_len=128, buckets=(64, 128), seed=42, balance_mode="row")
    s2 = LoopFuelBatchSampler(recs, tok, max_len=128, buckets=(64, 128), seed=42, balance_mode="row")

    items, pad1, fam1, df1 = s1.sample_microbatch(4, 10, 25, 75)
    xs1, ys1, ws1, vm1, ss1, sl1 = collate_icot_batch(
        tok, items, max_len=pad1, eos_id=eos_id, pad_id=pad_id,
        w_trace=1.0, w_answer=4.0, w_eos=1.0, device=torch.device("cpu"),
    )

    enc, items2, pad2, fam2, df2 = s2.sample_encoded_microbatch(
        4, 10, 25, 75, eos_id=eos_id, w_trace=1.0, w_answer=4.0, w_eos=1.0
    )
    xs2, ys2, ws2, vm2, ss2, sl2, nonpad, intra = collate_preencoded_icot_batch(
        enc, max_len=pad2, eos_id=eos_id, pad_id=pad_id, device=torch.device("cpu"), pack=False
    )

    assert items == items2 and pad1 == pad2 and fam1 == fam2 and df1 == df2
    assert ss1 == ss2 and sl1 == sl2 and not intra
    assert nonpad == int((xs1 != pad_id).sum().item())
    torch.testing.assert_close(xs2, xs1)
    torch.testing.assert_close(ys2, ys1)
    torch.testing.assert_close(ws2, ws1)
    torch.testing.assert_close(vm2, vm1)


def test_memory_prepare_read_meta_parity():
    torch.manual_seed(1729)
    cfg = MantisRaptorMemoryModelConfig(
        **_tiny_base(64),
        memory_max_events=8,
        memory_n_heads=4,
        memory_head_dim=4,
        memory_read_cycles=(2, 4),
    )
    model = MantisRaptorMemoryTransformer(cfg).eval()
    with torch.no_grad():
        model.episodic_memory.cycle_gates.fill_(0.5)
    h_sync = torch.randn(2, 16, cfg.d_model)
    events = [
        [EventSpan(0, 2, 2, 4, 4, 6, 6, 0), EventSpan(6, 8, 8, 10, 10, 12, 12, 0)],
        [EventSpan(1, 3, 3, 5, 5, 7, 7, 0)],
    ]
    state = model.episodic_memory.encode_sequence_events(h_sync, events)
    tok_pos = torch.arange(16).unsqueeze(0).expand(2, -1)
    tok_doc = torch.zeros((2, 16), dtype=torch.long)
    meta = model.episodic_memory.prepare_read_meta(state, tok_pos=tok_pos, tok_doc_id=tok_doc)

    z_a = torch.randn(2, 16, cfg.d_model)
    for cyc in (2, 4):
        out_cached, nm_c = model.episodic_memory.read(
            z_a, cyc, state, tok_pos=tok_pos, tok_doc_id=tok_doc, return_null_mass=True, read_meta=meta
        )
        out_fresh, nm_f = model.episodic_memory.read(
            z_a, cyc, state, tok_pos=tok_pos, tok_doc_id=tok_doc, return_null_mass=True, read_meta=None
        )
        torch.testing.assert_close(out_cached, out_fresh, rtol=0, atol=0)
        assert nm_c == nm_f


def test_speed_bench_script_and_queue(tmp_path):
    out_json = tmp_path / "bench.json"
    bench_main(
        [
            "--models",
            "raptor_32_32",
            "raptor_split_full",
            "raptor_asym_a48",
            "raptor_adaptive",
            "raptor_memory",
            "--cycles",
            "4",
            "--device",
            "cpu",
            "--tiny",
            "--warmup",
            "1",
            "--repeats",
            "1",
            "--out",
            str(out_json),
        ]
    )
    report = json.loads(out_json.read_text())
    assert set(report["models"]) == {
        "raptor_32_32",
        "raptor_split_full",
        "raptor_asym_a48",
        "raptor_adaptive",
        "raptor_memory",
    }
    for entry in report["models"].values():
        assert entry["runs"]["packed_4k_c4"]["real_tok_s"] > 0

    manifest = load_manifest(
        Path(__file__).parents[1] / "queues" / "mantis_raptor_next_speed_bench.yaml"
    )
    assert [j.name for j in manifest.jobs] == [
        "mantis_raptor_next_speed_eager_v1",
        "mantis_raptor_next_speed_compile_cycle_v1",
    ]
