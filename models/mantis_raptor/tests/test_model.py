"""Check both routing decisions, the two-input expert math and the causal boundary."""

import pytest
import torch
from torch.nn import functional as F

from models.mantis50.model import Mantis50ModelConfig, Mantis50Transformer
from models.mantis50.training import validate
from models.mantis_raptor import (
    MANTIS_RAPTOR_EXACT_PARAMS,
    MantisRaptorModelConfig,
    MantisRaptorTransformer,
    RaptorRouting,
)
from models.mantis_turbo.kernels.reference import compare_prep_ref


def tiny(**kwargs):
    return MantisRaptorModelConfig(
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
    return MantisRaptorTransformer(tiny()).eval()


def test_budget_and_optimizer():
    cfg = MantisRaptorModelConfig()
    net = MantisRaptorTransformer(cfg)
    assert (
        net.count_parameters()
        == cfg.expected_param_count()
        == MANTIS_RAPTOR_EXACT_PARAMS
        == 50_068_592
    )
    assert cfg.expected_param_count() == Mantis50ModelConfig().expected_param_count()
    assert [cfg.training_flops_per_token(2048, c) for c in (6, 9, 12)] == [
        336368136,
        418798272,
        501228408,
    ]
    cache = net.make_cache(device="cpu")
    assert (
        net.prefix_cycles == 0
        and cache.n_banks == 6
        and cache.persistent_bytes() == 12 * 1024**2
    )
    a, b = net.base.burrow_core.moe, net.compare.moe
    assert a.router.weight.shape == b.router.weight.shape == (32, 1024)
    assert a.n_shared_experts == 1 and b.n_shared_experts == 0
    assert not hasattr(b, "shared_w_gate")
    assert len({m.wq.weight.data_ptr() for m in net.base.sync_core}) == 4
    groups = net.param_groups(0.1, use_muon=True, core_lr_mult=0.7)
    members = [(id(p), g) for g in groups for p in g["params"]]
    assert sorted(i for i, _ in members) == sorted(map(id, net.parameters()))
    mapping = dict(members)
    for moe in (a, b):
        assert not mapping[id(moe.router.weight)]["use_muon"]
        for matrix in (moe.w_gate, moe.w_up, moe.w_down):
            assert (
                mapping[id(matrix)]["use_muon"]
                and mapping[id(matrix)]["lr_mult"] == 0.7
            )


@pytest.mark.parametrize("n", [1, 7])
def test_two_input_dispatch_matches_explicit_experts(model, n):
    bank = model.compare.moe
    diff, context = [torch.randn(n, 32, requires_grad=True) for _ in range(2)]
    # Uneven groups, repeated choices, empty expert 1 and both projection inputs distinct.
    ids = torch.tensor([[0, 3], [3, 2], [2, 3], [3, 0], [2, 0], [0, 2], [3, 2]])[:n]
    weights = torch.rand(n, 2).softmax(-1).requires_grad_()
    actual = bank._dispatch_routed(diff, ids, weights, "torch", up_flat=context)

    def expert(i, j):
        e = ids[i, j]
        return bank.w_down[e] @ (
            F.silu(bank.w_gate[e] @ diff[i]) * (bank.w_up[e] @ context[i])
        )

    ref = torch.stack(
        [sum(weights[i, j] * expert(i, j) for j in range(2)) for i in range(n)]
    )
    torch.testing.assert_close(actual, ref)
    grad = torch.randn_like(ref)
    params = (diff, context, weights, bank.w_gate, bank.w_up, bank.w_down)
    torch.testing.assert_close(
        torch.autograd.grad(actual, params, grad),
        torch.autograd.grad(ref, params, grad),
    )


def test_full_comparison_equations_and_gradients(model):
    layer = model.compare
    bank = layer.moe
    x = torch.randn(2, 3, 4, 32, requires_grad=True)
    bank.load_balance_bias.copy_(torch.tensor([-1.0, 0.0, 1.0, 2.0]))
    out, _, route = layer(x, decode_backend="custom")
    d, u, w = compare_prep_ref(
        x, layer.qk(x), layer.read, layer.write, layer.read_bias, layer.write_bias
    )
    scores = bank.router(torch.cat((u, d), -1))
    ids = (scores + bank.load_balance_bias).topk(2, dim=-1).indices
    weights = scores.gather(-1, ids).softmax(-1)
    assert ids.shape == (2, 3, 2)
    torch.testing.assert_close(route.ids, ids)
    torch.testing.assert_close(route.weights, weights)
    assert not torch.allclose(
        weights, (scores + bank.load_balance_bias).gather(-1, ids).softmax(-1)
    )
    dense = layer.down(F.silu(layer.gate(d)) * layer.up(u))

    def mv(matrix, v):
        return (matrix[ids] @ v.unsqueeze(-1)).squeeze(-1)

    routed = mv(
        bank.w_down,
        F.silu(mv(bank.w_gate, d.unsqueeze(-2))) * mv(bank.w_up, u.unsqueeze(-2)),
    )
    update = dense + (weights.unsqueeze(-1) * routed).sum(-2)
    ref = x + w.unsqueeze(-1) * update.unsqueeze(-2)
    torch.testing.assert_close(out, ref)
    grad = torch.randn_like(x)
    params = (x, *layer.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(out, params, grad), torch.autograd.grad(ref, params, grad)
    )


@torch.no_grad()
def test_identical_lanes_and_dense_control(model):
    same = torch.randn(2, 4, 1, 32).expand(-1, -1, 4, -1).contiguous()
    torch.testing.assert_close(model.compare(same)[0], same, atol=1e-7, rtol=0)
    x = torch.randint(2, 64, (2, 6))
    dense = Mantis50Transformer(tiny()).eval()
    mismatch = dense.load_state_dict(model.state_dict(), strict=False)
    assert not mismatch.missing_keys
    assert all(k.startswith("compare.moe.") for k in mismatch.unexpected_keys)
    for cycles in (0, 1, 6, 9, 12):
        out = model(
            x, cycles=cycles, compare_options=RaptorRouting(disable_routed=True)
        )[0]
        torch.testing.assert_close(out, dense(x, cycles=cycles)[0])
    assert not torch.equal(out, model(x, cycles=12)[0])


def test_zero_cycle_full_validation(model):
    model.train()
    model.cfg.default_eval_cycles = 0
    x = torch.tensor([[3, 4, 5, 6]])
    data = ({"prose": 1.0}, None, {"prose": [(x, x, x > 0)]})
    metrics = validate(model, data, "full", torch.device("cpu"))
    assert metrics["routing"] == {
        "domain": "prose",
        "a_switch_rates": [],
        "b_switch_rates": [],
        "compare_by_cycle": [],
    }
    assert model.training


@pytest.mark.parametrize("autocast", [False, True])
@torch.no_grad()
def test_disabling_routed_b_preserves_dense_arithmetic(model, autocast):
    layer = model.compare
    layer.moe.w_down.zero_()
    # Exercise a nonconstant controller as well as asymmetric lane weights.
    layer.read.normal_()
    layer.write.normal_()
    lanes = torch.randn(2, 8, 4, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        reference, ref_stats, _ = layer(lanes, return_stats=True)
        disabled, stats, route = layer(lanes, disable_routed=True, return_stats=True)
        torch.testing.assert_close(disabled, reference, rtol=0, atol=0)
        assert route is None and stats == ref_stats
        assert stats["b_dense_rms"] > 0 and stats["b_routed_rms"] == 0

        x = torch.tensor([[3, 4, 5, 6, 7]])
        baseline = model(x, cycles=9)[0]
        actual = model(
            x,
            cycles=9,
            compare_options=RaptorRouting(disable_routed=True),
            track_load=True,
        )[0]
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    assert not layer.moe._load_total and model.base.burrow_core.moe._load_total > 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@torch.no_grad()
def test_explicit_projection_dtype_and_cached_decode(model, dtype):
    model.to(dtype=dtype)
    x = torch.tensor([[3, 4, 5, 6]])
    logits = model(x, cycles=3)[0]
    assert logits.dtype == dtype and torch.isfinite(logits).all()
    predicted = model.generate_asymmetric(x, 1, cycles_answer=3)
    torch.testing.assert_close(predicted, logits[:, -1:].argmax(-1))


@torch.no_grad()
def test_capture_freeze_reweight_and_flip_replay(model):
    ids = torch.tensor([[5, 3, 9, 7, 2]])
    trace = []
    baseline = model(ids, cycles=6, compare_options=RaptorRouting(capture=trace))[0]
    assert len(trace) == 6
    replay = RaptorRouting(replay=tuple(trace))
    model.compare.moe.load_balance_bias.add_(torch.tensor([2.0, 2.0, -2.0, -2.0]))
    torch.testing.assert_close(
        model(ids, cycles=6, compare_options=replay)[0], baseline
    )
    flipped = model(ids, cycles=6, gear="flip_diff", compare_options=replay)[0]
    assert not torch.equal(flipped, baseline)
    fixed = []
    diag = model(
        ids,
        cycles=6,
        compare_options=RaptorRouting(freeze_first=True, capture=fixed),
        return_diagnostics=True,
    )[2]
    assert all(torch.equal(r.ids, fixed[0].ids) for r in fixed)
    assert any(not torch.equal(r.weights, fixed[0].weights) for r in fixed)
    assert diag["b_switch_rates"] == [0.0] * 5 and len(diag["compare_by_cycle"]) == 6
    assert any(rate > 0 for rate in diag["a_switch_rates"])
    with pytest.raises(ValueError, match="Missing cycle"):
        model(ids, cycles=7, compare_options=replay)


def test_checkpoint_replay_and_independent_counts(model):
    model.train()
    ids = torch.tensor([[3, 4, 5, 8, 7]])
    mask = ids != 4
    a, b = model.base.burrow_core.moe, model.compare.moe

    def run():
        model.zero_grad()
        model.reset_load_stats()
        trace = []
        for _ in range(2):
            out = model(
                ids,
                cycles=4,
                active_mask=mask,
                track_load=True,
                freeze_burrow1_routing=True,
                compare_options=RaptorRouting(capture=trace),
            )[0]
            out.square().mean().backward()
        assert len(trace) == 8
        for bank in (a, b):
            assert bank._load_total == bank._load_counts.sum() == 2 * 4 * 4 * 2
            assert bank.router.weight.grad.norm() > 0
        expected = torch.bincount(
            torch.cat([r.ids[mask].flatten() for r in trace]), minlength=4
        )
        torch.testing.assert_close(expected.float(), b._load_counts)
        return {name: p.grad.clone() for name, p in model.named_parameters()}

    reference = run()
    model.cfg.grad_checkpoint_burrow = True
    torch.testing.assert_close(run(), reference)
    before = [bank._load_counts.clone() for bank in (a, b)]
    stats = model.update_load_balance_biases(0.01)
    assert stats["load_max"] == max(stats["a_load_max"], stats["b_load_max"])
    for bank, counts in zip((a, b), before, strict=True):
        assert not bank._load_counts.any() and bank._load_total == 0
        torch.testing.assert_close(
            bank.load_balance_bias, 0.01 * torch.sign(0.25 - counts / counts.sum())
        )
    model.reset_load_stats()
    model(
        ids,
        cycles=2,
        track_load=True,
        compare_options=RaptorRouting(disable_routed=True),
    )
    assert a._load_total > 0 and b._load_total == 0


@torch.no_grad()
def test_cache_and_causal_isolation(model):
    x = torch.tensor([[8, 9, 1, 3, 7, 5, 6]])
    y = x.clone()
    y[0, 0] = 3
    z = x.clone()
    z[0, -1] = 3
    logits = model(x)[0]
    torch.testing.assert_close(model(y)[0][:, 3:], logits[:, 3:])
    torch.testing.assert_close(model(z)[0][:, :-1], logits[:, :-1])
    assert not torch.allclose(logits[:, 3:], model(y, intra_doc_mask=False)[0][:, 3:])
    x = x.clamp_min(2)
    cache = model.make_cache(device="cpu", dtype=torch.float32)
    for chunk in (x[:, :2], x[:, 2:-1]):
        assert (
            model(chunk, cache=cache, cycles=0, prefix_only=True, track_load=True)[0]
            is None
        )
    assert (
        not model.compare.moe._load_total and not model.base.burrow_core.moe._load_total
    )
    for cycles in (6, 9, 12):
        cache.seq_len = x.shape[1] - 1
        actual = model(x[:, -1:], cycles=cycles, cache=cache)[0]
        torch.testing.assert_close(
            actual, model(x, cycles=cycles)[0][:, -1:], rtol=1e-5, atol=2e-6
        )
    torch.testing.assert_close(
        model.generate_asymmetric(x, 1), model(x)[0][:, -1:].argmax(-1)
    )


@torch.no_grad()
def test_maze_fixed_routes_and_prefix(model):
    from types import SimpleNamespace

    from maze_loop_fuel.evaluate import Policy

    x = torch.tensor([[7, 5, 3, 9, 2, 8]])
    policy = Policy.__new__(Policy)
    policy.model = model
    policy.device = torch.device("cpu")
    policy.is_mantis = True
    policy.eval_depth = 6
    policy.prefix_cycles = model.prefix_cycles
    policy.tokenizer = SimpleNamespace(
        encode=lambda *a, **kw: SimpleNamespace(ids=x[0].tolist())
    )
    policy.letters = [2, 6, 9, 10]
    result = policy.score_interventions("")
    trace = []
    for name, options in [
        ("baseline", RaptorRouting(capture=trace)),
        ("disable_routed_b", RaptorRouting(disable_routed=True)),
        ("freeze_first_b", RaptorRouting(freeze_first=True)),
    ]:
        full = model(x, cycles=6, compare_options=options)[0][0, -1, policy.letters]
        torch.testing.assert_close(full, torch.tensor(result[name][0]))
    flip = model(
        x,
        cycles=6,
        gear="flip_diff",
        compare_options=RaptorRouting(replay=tuple(trace)),
    )[0]
    torch.testing.assert_close(
        flip[0, -1, policy.letters], torch.tensor(result["flip_diff_fixed_b"][0])
    )
