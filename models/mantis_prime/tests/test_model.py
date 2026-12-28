"""Verify the 50M budget, independent Sync passes, masking and sparse routing."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from models.mantis_prime import (
    MANTIS_PRIME_EXACT_PARAMS,
    MantisPrimeModelConfig,
    MantisPrimeTransformer,
)
from models.mantis_prime.preflight import check_gradients
from models.mantis_raptor.config import MantisRaptorModelConfig


def tiny(**kwargs):
    return MantisPrimeModelConfig(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=6,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        max_seq_len=10,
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


@pytest.fixture
def model():
    torch.manual_seed(1729)
    return MantisPrimeTransformer(tiny()).eval()


def test_budget_and_optimizer():
    cfg = MantisPrimeModelConfig()
    net = MantisPrimeTransformer(cfg)
    assert (
        net.count_parameters()
        == cfg.expected_param_count()
        == MANTIS_PRIME_EXACT_PARAMS
        == 50_068_592
    )
    assert cfg.default_eval_cycles == 9 and net.prefix_cycles == 0
    cache = net.make_cache(device="cpu")
    assert cache.n_banks == 6 and cache.persistent_bytes() == 12 * 1024**2
    moe = net.base.burrow_core.moe
    assert moe.router.weight.shape == (64, 1024)
    assert moe.top_k == 2 and moe.n_shared_experts == 1
    assert [cfg.training_flops_per_token(2048, c) for c in (6, 9, 12)] == [
        308056584,
        376330944,
        444605304,
    ]
    top4 = replace(cfg, top_k=4)
    assert top4.expected_param_count() == cfg.expected_param_count()
    for c in (6, 9, 12):
        assert top4.training_flops_per_token(
            2048, c
        ) == MantisRaptorModelConfig().training_flops_per_token(2048, c)

    groups = net.param_groups(0.1, use_muon=True, core_lr_mult=0.7)
    members = [(id(p), group) for group in groups for p in group["params"]]
    assert sorted(i for i, _ in members) == sorted(map(id, net.parameters()))
    mapping = dict(members)
    for block in net.base.sync_core:
        for name, p in block.named_parameters():
            group = mapping[id(p)]
            if "norm" in name:
                assert not group["use_muon"]
            else:
                assert group["use_muon"] and group["lr_mult"] == 0.7
    for matrix in (moe.w_gate, moe.w_up, moe.w_down, net.compare.gate.weight):
        assert mapping[id(matrix)]["use_muon"]
    for matrix in (moe.router.weight, net.tok_emb.weight, net.compare.qk.weight):
        assert not mapping[id(matrix)]["use_muon"]


@pytest.mark.parametrize(
    ("tied", "experts", "size"),
    [(True, 64, 40627952), (False, 32, 37452912), (True, 32, 28012272)],
)
def test_controls(tied, experts, size):
    cfg = MantisPrimeModelConfig(tie_sync=tied, n_routed_experts=experts)
    with torch.device("meta"):
        net = MantisPrimeTransformer(cfg)
    assert net.count_parameters() == cfg.expected_param_count() == size
    assert net.cfg.r_sync == 4 and len(net.base.sync_core) == (1 if tied else 4)


def test_independent_blocks_and_tied_equivalence(model):
    blocks = model.base.sync_core
    weights = [b.wq.weight for b in blocks]
    assert len({w.data_ptr() for w in weights}) == 4
    assert all(not torch.equal(w, weights[0]) for w in weights[1:])
    x = torch.tensor([[4, 9, 7, 2, 5]])
    model(x, cycles=3)[0].square().mean().backward()
    check_gradients(model)
    assert len({w.grad.data_ptr() for w in weights}) == 4
    assert all(not torch.equal(w.grad, weights[0].grad) for w in weights[1:])

    tied = MantisPrimeTransformer(tiny(tie_sync=True)).eval()
    model.load_state_dict(tied.state_dict(), strict=False)
    for block in blocks[1:]:
        block.load_state_dict(tied.base.sync_core[0].state_dict())
    torch.testing.assert_close(model(x)[0], tied(x)[0], rtol=0, atol=0)


@pytest.mark.parametrize("top_k", [2, 4])
def test_masked_assignments_and_checkpoint_replay(top_k):
    torch.manual_seed(1729)
    model = MantisPrimeTransformer(tiny(top_k=top_k))
    x = torch.tensor([[6, 2, 1, 3, 7, 4]])
    valid = torch.tensor([[True, True, False, True, True, False]])
    moe = model.base.burrow_core.moe

    def backward(use_checkpoint):
        model.cfg.grad_checkpoint_burrow = use_checkpoint
        model.zero_grad()
        model.reset_load_stats()
        model(x, cycles=3, active_mask=valid, track_load=True)[
            0
        ].square().mean().backward()
        assert moe._load_total == moe._load_counts.sum() == 4 * top_k * 3
        return [p.grad.clone() for p in model.parameters()]

    expected = backward(False)
    torch.testing.assert_close(backward(True), expected)
    counts = moe._load_counts.clone()
    diag = model.eval().routing_diagnostics(x, valid)
    assert diag["valid_positions"] == 4 and len(diag["by_cycle"]) == 12
    for cycle in diag["by_cycle"]:
        assert sum(cycle["assignments"]) == 4 * top_k
        assert cycle["expert_output_rms"] > 0 and cycle["compare_update_rms"] > 0
    expected_counts = torch.tensor(
        [r["assignments"] for r in diag["by_cycle"][:3]]
    ).sum(0)
    torch.testing.assert_close(expected_counts.float(), counts)
    torch.testing.assert_close(moe._load_counts, counts)
    stats = model.update_load_balance_biases(0.01)
    assert stats["inactive_experts"] == int((counts == 0).sum())
    assert moe._load_total == 0 and not moe._load_counts.any()
    torch.testing.assert_close(
        moe.load_balance_bias, 0.01 * torch.sign(1 / 6 - counts / counts.sum())
    )


def test_top4_routes_all_selected_experts_with_unbiased_weights(monkeypatch):
    import models.trapdoor24.model as ops

    bank = MantisPrimeTransformer(tiny(top_k=4)).base.burrow_core.moe
    z, delta = (torch.randn(1, 1, 32) for _ in range(2))
    bank.load_balance_bias.copy_(torch.tensor([-100.0, 20.0, 50.0, -100.0, 60.0, 10.0]))
    get_op = ops.get_op

    def forbid_top2(name, backend):
        assert name != "trapdoor_moe_decode"
        return get_op(name, backend)

    monkeypatch.setattr(ops, "get_op", forbid_top2)
    actual, idx = bank(z, delta, moe_decode_backend="custom")
    assert idx.flatten().tolist() == [4, 2, 1, 5]
    logits = bank.router(torch.cat((z, ops.parameter_free_rms(delta)), dim=-1))
    weights = logits.gather(-1, idx).softmax(-1)
    expected = bank.shared_w_down(F.silu(bank.shared_w_gate(z)) * bank.shared_w_up(z))
    for i, expert in enumerate(idx.flatten()):
        gated = F.silu(F.linear(z, bank.w_gate[expert])) * F.linear(
            z, bank.w_up[expert]
        )
        expected = expected + weights[..., i, None] * F.linear(
            gated, bank.w_down[expert]
        )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("options", [{}, {"top_k": 4}, {"tie_sync": True}])
@torch.no_grad()
def test_cached_decode_and_causal_isolation(options):
    torch.manual_seed(1729)
    net = MantisPrimeTransformer(tiny(**options)).eval()
    x = torch.tensor([[8, 9, 1, 3, 7, 5, 6]])
    y, z = x.clone(), x.clone()
    y[0, 0] = 3
    z[0, -1] = 3
    logits = net(x)[0]
    torch.testing.assert_close(net(y)[0][:, 3:], logits[:, 3:])
    torch.testing.assert_close(net(z)[0][:, :-1], logits[:, :-1])
    assert not torch.allclose(logits[:, 3:], net(y, intra_doc_mask=False)[0][:, 3:])
    x = x.clamp_min(2)
    cache = net.make_cache(device="cpu", dtype=torch.float32)
    for chunk in (x[:, :2], x[:, 2:-1]):
        assert (
            net(chunk, cycles=0, cache=cache, prefix_only=True, track_load=True)[0]
            is None
        )
    assert not net.base.burrow_core.moe._load_total
    for depth in (0, 6, 9, 12):
        cache.seq_len = x.shape[1] - 1
        actual = net(x[:, -1:], cache=cache, cycles=depth)[0]
        torch.testing.assert_close(
            actual, net(x, cycles=depth)[0][:, -1:], rtol=1e-5, atol=2e-6
        )
    torch.testing.assert_close(
        net.generate_asymmetric(x, 1), net(x)[0][:, -1:].argmax(-1)
    )
