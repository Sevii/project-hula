"""Verify Raptor-Asymmetric bank splits, common pool init, scaled zero-centered balancing, and resume."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from models.mantis_raptor_asymmetric import (
    MANTIS_RAPTOR_ASYMMETRIC_EXACT_PARAMS,
    RAPTOR_ASYMMETRIC_ARCH,
    MantisRaptorAsymmetricModelConfig,
    MantisRaptorAsymmetricTrainConfig,
    MantisRaptorAsymmetricTransformer,
)
from models.mantis_raptor_asymmetric.train import parse_args, run_training
from shared.model_api import evaluation_kwargs
from shared.posttrain.sft import measure_expert_usage_unpadded
from shared.queue.manifest import load_manifest


def tiny(n_a=6, n_b=2, **kwargs):
    return MantisRaptorAsymmetricModelConfig(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=n_a,
        n_compare_experts=n_b,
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


@pytest.mark.parametrize(("n_a", "n_b"), [(32, 32), (48, 16), (16, 48)])
def test_iso_param_and_flop_accounting(n_a, n_b):
    cfg = MantisRaptorAsymmetricModelConfig(n_routed_experts=n_a, n_compare_experts=n_b)
    net = MantisRaptorAsymmetricTransformer(cfg)
    assert (
        net.count_parameters()
        == cfg.expected_param_count()
        == MANTIS_RAPTOR_ASYMMETRIC_EXACT_PARAMS
        == 50_068_592
    )
    assert [cfg.training_flops_per_token(2048, c) for c in (6, 9, 12)] == [
        336368136,
        418798272,
        501228408,
    ]
    assert net.base.burrow_core.moe.router.weight.shape == (n_a, 1024)
    assert net.compare.moe.router.weight.shape == (n_b, 1024)


def test_common_expert_pool_partition_identity():
    a6 = MantisRaptorAsymmetricTransformer(tiny(6, 2, common_init_seed=1729))
    b6 = MantisRaptorAsymmetricTransformer(tiny(2, 6, common_init_seed=1729))
    eq = MantisRaptorAsymmetricTransformer(tiny(4, 4, common_init_seed=1729))

    # Global expert 3 lives in Gear A[3] of (6/2) and (4/4), and in Gear B[1] of (2/6).
    for attr in ("w_gate", "w_up", "w_down"):
        t_a6 = getattr(a6.base.burrow_core.moe, attr)[3]
        t_eq = getattr(eq.base.burrow_core.moe, attr)[3]
        t_b6 = getattr(b6.compare.moe, attr)[1]
        torch.testing.assert_close(t_a6, t_eq, rtol=0, atol=0)
        torch.testing.assert_close(t_a6, t_b6, rtol=0, atol=0)
    torch.testing.assert_close(
        a6.base.burrow_core.moe.router.weight[3],
        b6.compare.moe.router.weight[1],
        rtol=0,
        atol=0,
    )


@torch.no_grad()
def test_32_32_matches_standard_raptor_and_scaled_zero_centered_balancing():
    torch.manual_seed(1729)
    base_cfg = MantisRaptorModelConfig(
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
    )
    base = MantisRaptorTransformer(base_cfg).eval()
    asym = MantisRaptorAsymmetricTransformer(tiny(4, 4)).eval()
    asym.load_state_dict(base.state_dict(), strict=True)
    x = torch.randint(2, 64, (2, 6))
    torch.testing.assert_close(asym(x, cycles=6)[0], base(x, cycles=6)[0], rtol=0, atol=0)

    # Test scaled sqrt(32/E) + zero-centered load balancing on unequal banks (6 / 2).
    net = MantisRaptorAsymmetricTransformer(tiny(6, 2)).eval()
    net.reset_load_stats()
    net(x, cycles=4, track_load=True)
    stats = net.update_load_balance_biases(0.01)
    assert stats["a_eta_bank"] == pytest.approx(0.01 * math.sqrt(32.0 / 6.0))
    assert stats["b_eta_bank"] == pytest.approx(0.01 * math.sqrt(32.0 / 2.0))
    assert abs(stats["a_bias_mean"]) < 1e-6
    assert abs(stats["b_bias_mean"]) < 1e-6
    assert stats["a_rel_load_max"] == pytest.approx(6.0 * stats["a_load_max"])
    assert stats["b_rel_load_max"] == pytest.approx(2.0 * stats["b_load_max"])
    assert stats["rel_load_max"] == max(stats["a_rel_load_max"], stats["b_rel_load_max"])


def test_training_resume_registry_and_queues(tmp_path, monkeypatch):
    gen = tiny_recipe(tmp_path, monkeypatch, MantisRaptorAsymmetricTrainConfig, tiny(6, 2, common_init_seed=1729))
    recipe = next(gen)
    try:
        run = run_training(recipe)
        ref = torch.load(run / "ckpt_final.pt", weights_only=False)
        assert ref["arch"] == RAPTOR_ASYMMETRIC_ARCH
        cfg_res = type(recipe).resume(run / "ckpt_stable.pt", "resumed")
        resumed = run_training(cfg_res)
        actual = torch.load(resumed / "ckpt_final.pt", weights_only=False)
        for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
            torch.testing.assert_close(ref[key], actual[key], rtol=0, atol=0)

        model, state = load_model_from_ckpt(run / "ckpt_final_ema.pt", "cpu")
        assert model.ARCH == RAPTOR_ASYMMETRIC_ARCH and state["is_ema"]
        assert model.cfg.n_routed_experts == 6 and model.cfg.n_compare_experts == 2
        assert evaluation_kwargs(model) == {"cycles": 9, "intra_doc_mask": False}
        usage = measure_expert_usage_unpadded(
            model, [SimpleNamespace(prompt_ids=[5, 3, 2])], torch.device("cpu"), False
        )
        assert usage["probe_a_load_entropy"] > 0 and usage["probe_b_load_entropy"] > 0
    finally:
        gen.close()

    root = Path(__file__).parents[3] / "queues"
    preflight = load_manifest(root / "mantis_raptor_asymmetric_preflight.yaml")
    assert len(preflight.jobs) == 1
    pilot = load_manifest(root / "mantis_raptor_asymmetric_pilot_100m.yaml")
    assert len(pilot.jobs) == 10
    pilot_jobs = pilot.jobs[:3]
    parsed = [parse_args(job.cmd[3:]) for job in pilot_jobs]
    assert [(c.model.n_routed_experts, c.model.n_compare_experts) for c in parsed] == [
        (32, 32),
        (48, 16),
        (16, 48),
    ]
    assert all(c.model.common_init_seed == 1729 for c in parsed)
    assert all(c.depth_schedule_mode == "progressive" for c in parsed)
    assert all(c.mask_all_eos_transitions for c in parsed)
    assert all(c.save_pre_growth_ckpt for c in parsed)
    path_a_jobs = pilot.jobs[3:6]
    assert [j.depends_on for j in path_a_jobs] == [[p.name] for p in pilot_jobs]
    eval_jobs = pilot.jobs[6:]
    assert [j.name for j in eval_jobs] == [
        "mantis_raptor_asym_100m_depth_v1",
        "mantis_raptor_asym_100m_lua_pairs_v1",
        "mantis_raptor_asym_100m_validation_v1",
        "mantis_raptor_asym_100m_retention_v1",
    ]
    for ej in eval_jobs:
        assert ej.depends_on == [j.name for j in path_a_jobs]
