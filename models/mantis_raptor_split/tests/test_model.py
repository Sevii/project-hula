"""Verify Raptor-Split math, donor parity, rank-2/3 writeback, interventions and caching."""

import pytest
import torch
from torch.nn import functional as F

from models.mantis_raptor import (
    MantisRaptorModelConfig,
    MantisRaptorTransformer,
)
from models.mantis_raptor_split import (
    MANTIS_RAPTOR_SPLIT_EXACT_PARAMS,
    SPLIT_FORMS,
    MantisRaptorSplitModelConfig,
    MantisRaptorSplitTransformer,
    SplitRouting,
    load_from_raptor_donor,
)
from models.mantis_turbo.kernels.reference import compare_prep_ref


def tiny(split_form="full", **kwargs):
    return MantisRaptorSplitModelConfig(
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
        split_form=split_form,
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


@pytest.mark.parametrize(
    ("split_form", "added", "exact_total"),
    [
        ("gain", 4, 50_068_596),
        ("bias", 4, 50_068_596),
        ("key", 36, 50_068_628),
        ("qk", 68, 50_068_660),
        ("full", 196, 50_068_788),
    ],
)
def test_budget_param_groups_and_cache(split_form, added, exact_total):
    cfg = MantisRaptorSplitModelConfig(split_form=split_form, split_lr_mult=2.5)
    net = MantisRaptorSplitTransformer(cfg)
    assert cfg.split_param_count() == added
    assert net.count_parameters() == cfg.expected_param_count() == exact_total
    if split_form == "full":
        assert exact_total == MANTIS_RAPTOR_SPLIT_EXACT_PARAMS
    assert cfg.training_flops_per_token(2048, 9) > MantisRaptorModelConfig().training_flops_per_token(
        2048, 9
    )

    cache = net.make_cache(device="cpu")
    assert net.prefix_cycles == 0 and cache.n_banks == 6
    assert cache.persistent_bytes() == 12 * 1024**2

    groups = net.param_groups(0.1, use_muon=True, core_lr_mult=0.7)
    members = [(id(p), g) for g in groups for p in g["params"]]
    assert sorted(i for i, _ in members) == sorted(map(id, net.parameters()))
    mapping = dict(members)
    split_params = net.compare.split_parameters()
    assert sum(p.numel() for p in split_params) == added
    for p in split_params:
        g = mapping[id(p)]
        assert not g["use_muon"] and g["weight_decay"] == 0.0 and g["lr_mult"] == 2.5


@pytest.mark.parametrize("n", [1, 7])
def test_per_slot_dispatch_matches_explicit_experts_and_sum(n):
    torch.manual_seed(1729)
    net = MantisRaptorSplitTransformer(tiny("full")).eval()
    bank = net.compare.moe
    diff, context = [torch.randn(n, 32, requires_grad=True) for _ in range(2)]
    ids = torch.tensor([[0, 3], [3, 2], [2, 3], [3, 0], [2, 0], [0, 2], [3, 2]])[:n]
    weights = torch.rand(n, 2).softmax(-1).requires_grad_()

    slots = bank._dispatch_routed_per_slot(diff, ids, weights, "torch", up_flat=context)
    summed = bank._dispatch_routed(diff, ids, weights, "torch", up_flat=context)
    torch.testing.assert_close(slots.sum(dim=1), summed, rtol=0, atol=0)

    def expert(i, j):
        e = ids[i, j]
        return weights[i, j] * (
            bank.w_down[e] @ (F.silu(bank.w_gate[e] @ diff[i]) * (bank.w_up[e] @ context[i]))
        )

    ref = torch.stack(
        [torch.stack([expert(i, j) for j in range(2)], dim=0) for i in range(n)], dim=0
    )
    torch.testing.assert_close(slots, ref)
    grad = torch.randn_like(ref)
    params = (diff, context, weights, bank.w_gate, bank.w_up, bank.w_down)
    torch.testing.assert_close(
        torch.autograd.grad(slots, params, grad),
        torch.autograd.grad(ref, params, grad),
    )


@pytest.mark.parametrize("split_form", SPLIT_FORMS)
def test_split_equations_step1_zero_init_grads_and_nonzero_offsets(split_form):
    torch.manual_seed(1729)
    net = MantisRaptorSplitTransformer(tiny(split_form)).eval()
    layer = net.compare
    bank = layer.moe
    x = torch.randn(2, 3, 4, 32, requires_grad=True)

    # Step-1 gradient check while offsets are still zero.
    out0, _, _ = layer(x)
    out0.square().mean().backward()
    for p in layer.split_parameters():
        assert p.grad is not None and p.grad.norm().item() > 0
    net.zero_grad()

    # Now populate nonzero offsets and check exact forward + backward equations.
    with torch.no_grad():
        for p in layer.split_parameters():
            p.normal_(0.0, 0.4)
        layer.read.normal_(0.0, 0.3)
        layer.write.normal_(0.0, 0.3)

    x2 = x.detach().requires_grad_(True)
    out, _, route = layer(x2)

    # Independent reference computation.
    lf = x2.float()
    inv_rms = torch.rsqrt(lf.square().mean(dim=-1, keepdim=True) + layer.rmsnorm_eps)
    qk = layer.qk(x2).float() * inv_rms
    q, k = qk.split(layer.rank, dim=-1)
    d, u, w = compare_prep_ref(
        x2, layer.qk(x2), layer.read, layer.write, layer.read_bias, layer.write_bias
    )
    z = k @ layer.write.float() + layer.write_bias.float()
    dense = layer.down(F.silu(layer.gate(d)) * layer.up(u))

    scores = bank.router(torch.cat((u, d), -1))
    ref_ids = (scores + bank.load_balance_bias).topk(2, dim=-1).indices
    ref_weights = scores.gather(-1, ref_ids).softmax(-1)
    torch.testing.assert_close(route.ids, ref_ids)
    torch.testing.assert_close(route.weights, ref_weights)

    def mv(matrix, v):
        return (matrix[ref_ids] @ v.unsqueeze(-1)).squeeze(-1)

    routed_slots = ref_weights.unsqueeze(-1) * mv(
        bank.w_down,
        F.silu(mv(bank.w_gate, d.unsqueeze(-2))) * mv(bank.w_up, u.unsqueeze(-2)),
    )
    routed = routed_slots.sum(dim=-2)

    if split_form == "gain":
        v = ((1.0 + layer.split_gain.float().tanh()) * z).tanh()
        ref = x2 + w.unsqueeze(-1) * dense.unsqueeze(-2) + v.unsqueeze(-1) * routed.unsqueeze(-2)
    elif split_form == "bias":
        v = (z + layer.split_write_bias.float()).tanh()
        ref = x2 + w.unsqueeze(-1) * dense.unsqueeze(-2) + v.unsqueeze(-1) * routed.unsqueeze(-2)
    elif split_form == "key":
        v = (z + k @ layer.split_write_k.float() + layer.split_write_bias.float()).tanh()
        ref = x2 + w.unsqueeze(-1) * dense.unsqueeze(-2) + v.unsqueeze(-1) * routed.unsqueeze(-2)
    elif split_form == "qk":
        v = (
            z
            + q @ layer.split_write_q.float()
            + k @ layer.split_write_k.float()
            + layer.split_write_bias.float()
        ).tanh()
        ref = x2 + w.unsqueeze(-1) * dense.unsqueeze(-2) + v.unsqueeze(-1) * routed.unsqueeze(-2)
    else:
        z_qk = (
            z
            + q @ layer.split_write_q.float()
            + k @ layer.split_write_k.float()
            + layer.split_write_bias.float()
        )
        v = (z_qk.unsqueeze(-2) + layer.split_expert_bias.float()[ref_ids]).tanh()
        ref = (
            x2
            + w.unsqueeze(-1) * dense.unsqueeze(-2)
            + torch.einsum("btkl,btkd->btld", v, routed_slots)
        )

    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    grad = torch.randn_like(x2)
    params = (x2, *layer.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(out, params, grad),
        torch.autograd.grad(ref, params, grad),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("split_form", SPLIT_FORMS)
@pytest.mark.parametrize("autocast", [False, True])
@torch.no_grad()
def test_exact_donor_parity_and_identical_lanes_invariant(split_form, autocast):
    torch.manual_seed(1729)
    donor_cfg = MantisRaptorModelConfig(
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
    donor = MantisRaptorTransformer(donor_cfg).eval()
    donor.compare.read.normal_(0.0, 0.3)
    donor.compare.write.normal_(0.0, 0.3)
    donor.compare.moe.load_balance_bias.copy_(torch.tensor([-0.5, 0.2, 0.8, -0.1]))
    donor_ckpt = {
        "arch": donor.ARCH,
        "model_config": donor_cfg.to_dict(),
        "model_state_dict": donor.state_dict(),
    }
    split_model, _ = load_from_raptor_donor(donor_ckpt, split_form=split_form)
    split_model.eval()

    x = torch.randint(2, 64, (2, 6))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        for cycles in (0, 6, 9, 12):
            ref = donor(x, cycles=cycles)[0]
            got = split_model(x, cycles=cycles)[0]
            torch.testing.assert_close(got, ref, rtol=0, atol=0)

    # Identical-lanes invariant must still hold with large nonzero split offsets.
    for p in split_model.compare.split_parameters():
        p.normal_(0.0, 2.0)
    same = torch.randn(2, 4, 1, 32).expand(-1, -1, 4, -1).contiguous()
    torch.testing.assert_close(split_model.compare(same)[0], same, atol=1e-7, rtol=0)


@torch.no_grad()
def test_interventions_and_rank_singular_values():
    torch.manual_seed(1729)
    net = MantisRaptorSplitTransformer(tiny("full")).eval()
    for p in net.compare.split_parameters():
        p.normal_(0.0, 0.8)
    x = torch.randint(2, 64, (2, 6))

    full_out, _, full_diag = net(x, cycles=6, return_diagnostics=True)
    tied_out, _, tied_diag = net(
        x, cycles=6, compare_options=SplitRouting(tie_writes=True), return_diagnostics=True
    )
    qk_only_out, _, qk_diag = net(
        x,
        cycles=6,
        compare_options=SplitRouting(disable_expert_offsets=True),
        return_diagnostics=True,
    )
    dense_out, _, dense_diag = net(
        x,
        cycles=6,
        compare_options=SplitRouting(disable_routed=True),
        return_diagnostics=True,
    )

    assert not torch.allclose(full_out, tied_out)
    assert not torch.allclose(full_out, qk_only_out)
    assert not torch.allclose(tied_out, qk_only_out)
    assert not torch.allclose(tied_out, dense_out)

    # Tied writes produce rank-1 ΔL; QK-only produces rank-2; Full produces rank-3.
    assert tied_diag["b_split_coeff_diff_rms"] == 0.0
    assert tied_diag["b_delta_s2_ratio"] < 1e-3
    assert qk_diag["b_delta_s2_ratio"] > 1e-2
    assert qk_diag["b_delta_s3_ratio"] < 1e-3
    assert full_diag["b_delta_s2_ratio"] > 1e-2
    assert full_diag["b_delta_s3_ratio"] > 1e-2
    assert dense_diag["b_routed_rms"] == 0.0 and dense_diag["b_split_coeff_diff_rms"] == 0.0
    assert 0.0 < full_diag["b_write_tanh_deriv_mean"] <= 1.0


def test_checkpoint_replay_and_cached_isolation():
    torch.manual_seed(1729)
    net = MantisRaptorSplitTransformer(tiny("full"))
    with torch.no_grad():
        for p in net.compare.split_parameters():
            p.normal_(0.0, 0.5)
    net.train()
    ids = torch.tensor([[3, 4, 5, 8, 7]])
    mask = ids != 4

    def run():
        net.zero_grad()
        net.reset_load_stats()
        out = net(ids, cycles=4, active_mask=mask, track_load=True)[0]
        out.square().mean().backward()
        return {name: p.grad.clone() for name, p in net.named_parameters()}

    ref = run()
    net.cfg.grad_checkpoint_burrow = True
    torch.testing.assert_close(run(), ref)

    net.eval()
    with torch.no_grad():
        x = torch.tensor([[8, 9, 1, 3, 7, 5, 6]])
        y = x.clone()
        y[0, 0] = 3
        logits = net(x, cycles=6)[0]
        torch.testing.assert_close(net(y, cycles=6)[0][:, 3:], logits[:, 3:])

        x = x.clamp_min(2)
        cache = net.make_cache(device="cpu", dtype=torch.float32)
        assert net(x[:, :-1], cache=cache, cycles=0, prefix_only=True)[0] is None
        for cycles in (6, 9, 12):
            cache.seq_len = x.shape[1] - 1
            actual = net(x[:, -1:], cycles=cycles, cache=cache)[0]
            torch.testing.assert_close(
                actual, net(x, cycles=cycles)[0][:, -1:], rtol=1e-5, atol=2e-6
            )
