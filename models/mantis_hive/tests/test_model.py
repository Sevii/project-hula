"""Small numerical tests exercise all loop depths with actual attention and routing."""

import pytest
import torch

from models.mantis50.model import Mantis50Transformer
from models.mantis_hive.config import MANTIS_HIVE_EXACT_PARAMS, MantisHiveModelConfig
from models.mantis_hive.model import MantisHiveTransformer


def tiny(**kwargs):
    return MantisHiveModelConfig(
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
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def model():
    torch.manual_seed(1729)
    return MantisHiveTransformer(tiny()).eval()


@torch.no_grad()
def test_loop_fuel_hive_probes(model):
    from models.trapdoor24.icot import _depth_kw, _gen_asym

    ids = torch.tensor([[4, 5, 6]])
    assert _depth_kw(model, 9) == {"cycles": 9}
    # Match greedy full-sequence evaluation, including the uncached control.
    for depth in (0, 3, 9, 12):
        first = model(ids, cycles=depth)[0][:, -1].argmax(-1, keepdim=True)
        second = model(torch.cat((ids, first), dim=1), cycles=depth)[0][:, -1].argmax(-1, keepdim=True)
        expected = torch.cat((first, second), dim=1)
        assert torch.equal(_gen_asym(model, ids, 2, depth, -1), expected)
        assert torch.equal(_gen_asym(model, ids, 2, depth, first.item()), first)


def test_budget_and_optimizer_groups():
    cfg = MantisHiveModelConfig()
    model = MantisHiveTransformer(cfg)
    assert (
        model.count_parameters()
        == cfg.expected_param_count()
        == MANTIS_HIVE_EXACT_PARAMS
    )
    assert [cfg.training_flops_per_token(2048, c) for c in (6, 9, 12)] == [
        309632904,
        377907264,
        446181624,
    ]
    assert model.make_cache(device="cpu").persistent_bytes() == 14 * 1024**2
    sync = model.base.sync_core
    assert len({m.wq.weight.data_ptr() for m in sync}) == 4
    assert not torch.equal(sync[0].wq.weight, sync[1].wq.weight)
    groups = model.param_groups(0.1, use_muon=True, core_lr_mult=0.7)
    params = [id(p) for group in groups for p in group["params"]]
    assert sorted(params) == sorted(map(id, model.parameters()))
    assert params.count(id(model.base.coda.w_ro)) == 1


@torch.no_grad()
def test_bank_sequence_and_single_memory_control(model):
    ids = torch.tensor([[8, 7, 9, 6]])
    control = Mantis50Transformer(tiny()).eval()
    result = control.load_state_dict(model.state_dict(), strict=False)
    assert not result.missing_keys and all(
        "snapshot_latch" in key for key in result.unexpected_keys
    )
    for c in (0, 1, 2, 3):
        torch.testing.assert_close(model(ids, cycles=c)[0], control(ids, cycles=c)[0])
    keys = []
    original = model.base.burrow_core._cross_attn

    def observe(q, k, *args, **kwargs):
        keys.append(k)
        return original(q, k, *args, **kwargs)

    model.base.burrow_core._cross_attn = observe
    hive = model(ids, cycles=12)[0]
    assert keys[0] is not keys[3]
    assert [k is keys[3] for k in keys] == [
        False,
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
    ]
    model.cfg.memory_mode = "original"
    for c in (4, 6, 9, 12):
        torch.testing.assert_close(model(ids, cycles=c)[0], control(ids, cycles=c)[0])
    assert not torch.equal(hive, model(ids, cycles=12)[0])


@torch.no_grad()
def test_packed_and_future_isolation(model):
    values = []
    model.base.snapshot_latch.register_forward_hook(
        lambda m, args, out: values.append(out[1])
    )
    x = torch.tensor([[5, 7, 1, 3, 4, 8]])
    y = x.clone()
    y[:, 0] = 9
    z = x.clone()
    z[:, -1] = 9
    a, b, c = [model(ids, cycles=6)[0] for ids in (x, y, z)]
    torch.testing.assert_close(a[:, 3:], b[:, 3:])
    torch.testing.assert_close(a[:, :-1], c[:, :-1])
    torch.testing.assert_close(values[0][:, :, 3:], values[1][:, :, 3:])
    torch.testing.assert_close(values[0][:, :, :-1], values[2][:, :, :-1])
    assert not torch.allclose(
        model(y, cycles=6, intra_doc_mask=False)[0][:, 3:], a[:, 3:]
    )


@torch.no_grad()
@pytest.mark.parametrize("chunks", [(9,), (2, 3, 4), (1,) * 9])
def test_prefill_rewind_and_capacity(model, chunks):
    ids = torch.arange(2, 12)[None]
    cache = model.make_cache(device="cpu", dtype=torch.float32)
    for t in chunks:
        old = cache.seq_len
        assert (
            model(ids[:, old : old + t], cycles=3, cache=cache, prefix_only=True)[0]
            is None
        )
        assert cache.bank_lengths == [old + t] * 7
    for c in (3, 6, 9, 12, 15):
        cache.seq_len = 9
        actual = model(ids[:, -1:], cycles=c, cache=cache)[0]
        torch.testing.assert_close(
            actual, model(ids, cycles=c)[0][:, -1:], atol=2e-6, rtol=1e-5
        )
    with pytest.raises(ValueError):
        model(ids[:, :1], cache=cache)
    cache.seq_len = 0
    for c in (0, 1, 2):
        with pytest.raises(ValueError, match="three cycles"):
            model(ids, cycles=c, cache=cache)
    with pytest.raises(ValueError, match="incomplete"):
        cache.seq_len = 1
    assert cache.bank_lengths == [0] * 7
    with pytest.raises(ValueError, match="seven-bank"):
        model(ids, cache=model.base.make_cache(device="cpu"))
    torch.testing.assert_close(
        model.generate_asymmetric(ids[:, :1], 1), model(ids[:, :1])[0].argmax(-1)
    )


@pytest.mark.parametrize("mode", ["hive", "self"])
def test_snapshot_gradient(model, mode):
    model.cfg.memory_mode = mode
    saved = []

    def keep(module, args, out):
        out[1].retain_grad()
        saved.append(out[1])

    model.base.snapshot_latch.register_forward_hook(keep)
    model(torch.tensor([[8, 9, 3, 4]]), cycles=4)[0][0, -1, 0].backward()
    assert len(saved) == 1
    grad = saved[0].grad
    assert grad[:, :, -1].abs().sum() > 0
    assert bool(grad[:, :, :-1].abs().sum() > 0) == (mode == "hive")
    if mode == "hive":
        for proj in [model.base.snapshot_latch.wk, model.base.snapshot_latch.wv]:
            assert proj.weight.grad.abs().sum() > 0


def test_checkpoint_gradients_and_loads(model):
    x = torch.tensor([[4, 7, 5, 8]])
    model.train()

    def step():
        model.zero_grad()
        model.reset_load_stats()
        model(x, cycles=6, track_load=True, active_mask=x != 7)[
            0
        ].square().mean().backward()
        moe = model.base.burrow_core.moe
        assert moe._load_counts.sum() == moe._load_total == 3 * 2 * 6
        return {name: p.grad.clone() for name, p in model.named_parameters()}

    ref = step()
    model.cfg.grad_checkpoint_burrow = True
    torch.testing.assert_close(step(), ref)


@torch.no_grad()
@pytest.mark.parametrize("mode", ["hive", "self", "sync", "original"])
def test_incremental_prediction_and_reset(model, mode):
    model.cfg.memory_mode = mode
    ids = torch.tensor([[7, 8, 4, 6, 3, 9, 2], [5, 3, 9, 8, 6, 9, 8]])
    ref = model(ids, cycles=6)[0]
    cache = model.make_cache(batch_size=2, device="cpu", dtype=torch.float32)
    chunks = [
        model(ids[:, sl], cycles=6, cache=cache)[0]
        for sl in (slice(0, 2), slice(2, 6), slice(6, 7))
    ]
    torch.testing.assert_close(torch.cat(chunks, dim=1), ref)
    cache.seq_len = 0
    torch.testing.assert_close(
        model(ids[:, 3:], cycles=6, cache=cache)[0], model(ids[:, 3:], cycles=6)[0]
    )


@torch.no_grad()
def test_cache_requires_all_banks_and_skips_exit(model):
    x = torch.tensor([[4, 9, 5]])
    cache = model.make_cache(device="cpu", dtype=torch.float32)
    cache.update(0, cache.k_banks[0][:, :, :1], cache.v_banks[0][:, :, :1], 0)
    with pytest.raises(ValueError, match="Incomplete"):
        model(x, cycles=3, cache=cache, prefix_only=True)
    cache.seq_len = 0
    calls = []
    model.base.coda.w_down.register_forward_hook(lambda *args: calls.append(1))
    model(x, cycles=3, cache=cache, prefix_only=True)
    assert not calls
    model(x, cycles=6, cache=cache)
    assert calls == [1]


@torch.no_grad()
def test_maze_sweep_and_interventions_match_full(model):
    from types import SimpleNamespace

    from maze_loop_fuel.evaluate import CAUSAL_INTERVENTIONS, Policy

    ids = torch.tensor([[7, 5, 3, 9, 2, 8]])
    policy = Policy.__new__(Policy)
    policy.device = torch.device("cpu")
    policy.is_mantis = True
    policy.model = model
    policy.eval_depth = 6
    policy.prefix_cycles = model.prefix_cycles
    policy.tokenizer = SimpleNamespace(
        encode=lambda *a, **kw: SimpleNamespace(ids=ids[0].tolist())
    )
    policy.letters = [2, 6, 9, 10]
    for c, (scores, _) in policy._score("", (0, 1, 2, 3, 6, 9, 12)).items():
        ref = model(ids, cycles=c)[0][0, -1, policy.letters]
        torch.testing.assert_close(torch.tensor(scores), ref)
    results = policy.score_interventions("")
    for key, kwargs in CAUSAL_INTERVENTIONS:
        ref = model(ids, cycles=6, **kwargs)[0][0, -1, policy.letters]
        torch.testing.assert_close(torch.tensor(results[key][0]), ref)
