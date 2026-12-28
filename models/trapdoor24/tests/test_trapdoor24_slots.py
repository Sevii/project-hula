"""Causality, packed-document isolation, cache/greedy parity, reset-V, and gradient tests for Trapdoor24 slots."""

from __future__ import annotations

import pytest
import torch

from models.trapdoor24.config import TRAPDOOR24_EXACT_PARAMS, Trapdoor24ModelConfig, Trapdoor24SlotMode
from models.trapdoor24.model import Trapdoor24KVCache, Trapdoor24Transformer as Trapdoor24


def _tiny_cfg(slot_mode: Trapdoor24SlotMode = "none", *, grad_ckpt: bool = False) -> Trapdoor24ModelConfig:
    return Trapdoor24ModelConfig(
        vocab_size=64,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=128,
        d_ff_sync=128,
        d_ff_coda=128,
        anchor_bottleneck=16,
        n_routed_experts=4,
        n_shared_experts=1,
        d_expert=32,
        top_k=2,
        k_lanes=4,
        mhc_sig_dim=8,
        mhc_delta_dim=16,
        mhc_hidden_dim=16,
        sinkhorn_iters=6,
        r_sync=2,
        default_eval_burrow=4,
        max_train_burrow=6,
        max_seq_len=64,
        slot_mode=slot_mode,
        n_slots=8,
        n_slot_heads=4,
        slot_head_dim=8,
        slot_init_rank=16,
        slot_ctrl_ff=36,
        grad_checkpoint_burrow=grad_ckpt,
    )


def _activate_slot_outputs(model: Trapdoor24, seed: int = 7) -> None:
    """Make zero-init residual projections non-zero to exercise read/write/ctrl paths."""
    dev = next(model.parameters()).device
    g = torch.Generator(device=dev).manual_seed(seed)
    with torch.no_grad():
        assert model.burrow_core is not None
        if model.burrow_core.slots is not None:
            model.burrow_core.slots.w_o.weight.normal_(0.0, 0.1, generator=g)
        if model.burrow_core.ctrl_mlp is not None:
            model.burrow_core.ctrl_mlp.w_down.weight.normal_(0.0, 0.1, generator=g)


def test_full_size_param_counts_and_mlp_ctrl_match() -> None:
    base_cfg = Trapdoor24ModelConfig(slot_mode="none")
    ro_cfg = Trapdoor24ModelConfig(slot_mode="readonly")
    wr_cfg = Trapdoor24ModelConfig(slot_mode="writable")
    mlp_cfg = Trapdoor24ModelConfig(slot_mode="mlp_ctrl")

    assert base_cfg.expected_param_count() == TRAPDOOR24_EXACT_PARAMS
    for cfg in (base_cfg, ro_cfg, wr_cfg, mlp_cfg):
        m = Trapdoor24(cfg)
        assert m.count_parameters() == cfg.expected_param_count()

    extra_wr = wr_cfg.extra_slot_params()
    extra_mlp = mlp_cfg.extra_slot_params()
    assert abs(extra_wr - extra_mlp) / extra_wr < 0.002, (extra_wr, extra_mlp)


def test_warm_start_exact_identity() -> None:
    torch.manual_seed(11)
    base = Trapdoor24(_tiny_cfg("none")).eval()
    base_sd = base.state_dict()
    ids = torch.randint(2, 60, (2, 16))
    with torch.no_grad():
        ref_logits, _, _ = base(ids, r_burrow=4)

    for mode in ("readonly", "writable", "mlp_ctrl"):
        arm = Trapdoor24(_tiny_cfg(mode)).eval()  # type: ignore[arg-type]
        missing, unexpected = arm.load_state_dict(base_sd, strict=False)
        assert not unexpected
        assert missing
        with torch.no_grad():
            logits, _, _ = arm(ids, r_burrow=4)
        assert (logits - ref_logits).abs().max().item() == 0.0


@pytest.mark.parametrize("mode", ["readonly", "writable"])
def test_token_slot_causality_perturbation(mode: Trapdoor24SlotMode) -> None:
    torch.manual_seed(21)
    model = Trapdoor24(_tiny_cfg(mode)).eval()
    _activate_slot_outputs(model)
    ids = torch.randint(2, 60, (2, 12))
    target_pos = 5
    delta = torch.full((model.cfg.n_slot_heads, model.cfg.n_slots, model.cfg.slot_head_dim), 2.5)
    with torch.no_grad():
        clean, _, _ = model(ids, r_burrow=4)
        perturbed, _, _ = model(ids, r_burrow=4, slot_init_perturb=(target_pos, delta))

    diff = (perturbed - clean).abs()
    assert diff[:, target_pos, :].max().item() > 1e-3
    other_mask = torch.ones(12, dtype=torch.bool)
    other_mask[target_pos] = False
    # Allow 1-2 FP32 GEMM batch-tiling ULPs (~1e-7) when MoE routing order changes at target_pos
    assert diff[:, other_mask, :].max().item() < 1e-5


@pytest.mark.parametrize("mode", ["none", "readonly", "writable", "mlp_ctrl"])
def test_packed_document_isolation(mode: Trapdoor24SlotMode) -> None:
    torch.manual_seed(31)
    model = Trapdoor24(_tiny_cfg(mode)).eval()
    _activate_slot_outputs(model)
    # Two packed documents separated by eos_id=1 at index 7
    doc_a = torch.tensor([[5, 9, 12, 14, 18, 22, 27, 1, 30, 33, 36, 40, 44, 48, 52, 55]])
    doc_b = doc_a.clone()
    doc_b[0, :7] = torch.tensor([6, 10, 13, 15, 19, 23, 28])
    with torch.no_grad():
        la, _, _ = model(doc_a, r_burrow=4, intra_doc_mask=True, use_flex_mask=False)
        lb, _, _ = model(doc_b, r_burrow=4, intra_doc_mask=True, use_flex_mask=False)
    # Doc 2 positions [8:] must be isolated (allowing ~1e-7 FP32 MoE GEMM batch-tiling ULP)
    assert (la[:, 8:, :] - lb[:, 8:, :]).abs().max().item() < 1e-5


@pytest.mark.parametrize("mode", ["none", "readonly", "writable", "mlp_ctrl"])
@pytest.mark.parametrize("reset_v", [False, True])
def test_full_vs_cached_asymmetric_logits_and_greedy_parity(mode: Trapdoor24SlotMode, reset_v: bool) -> None:
    if reset_v and mode != "writable":
        pytest.skip("reset_v intervention applies to writable arm")
    torch.manual_seed(41)
    model = Trapdoor24(_tiny_cfg(mode)).eval()
    _activate_slot_outputs(model)
    prompt = torch.randint(2, 60, (1, 14))
    rb = 4

    with torch.no_grad():
        full_logits, _, _ = model(
            prompt, r_burrow=rb, intra_doc_mask=False, reset_slot_v_before_read=reset_v
        )
        cache = Trapdoor24KVCache(model.cfg, batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
        model(prompt[:, :-1], r_burrow=0, cache=cache)
        cached_last, _, _ = model(
            prompt[:, -1:], r_burrow=rb, cache=cache, reset_slot_v_before_read=reset_v
        )
        assert (full_logits[:, -1:, :] - cached_last).abs().max().item() < 1e-4

        # Greedy decode parity over 6 tokens
        gen_cached = model.generate_asymmetric(
            prompt, max_new_tokens=6, r_burrow_answer=rb, eos_id=999, reset_slot_v_before_read=reset_v
        )
        cur = prompt.clone()
        gen_full = []
        for _ in range(6):
            lg, _, _ = model(cur, r_burrow=rb, intra_doc_mask=False, reset_slot_v_before_read=reset_v)
            nt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_full.append(nt)
            cur = torch.cat((cur, nt), dim=1)
        gen_full_t = torch.cat(gen_full, dim=1)
        assert torch.equal(gen_cached, gen_full_t)


def test_reset_v_intervention_exact_at_depth1_and_diverges_at_depth4() -> None:
    torch.manual_seed(51)
    model = Trapdoor24(_tiny_cfg("writable")).eval()
    _activate_slot_outputs(model)
    ids = torch.randint(2, 60, (2, 10))
    with torch.no_grad():
        l1_norm, _, _ = model(ids, r_burrow=1, reset_slot_v_before_read=False)
        l1_reset, _, _ = model(ids, r_burrow=1, reset_slot_v_before_read=True)
        assert (l1_norm - l1_reset).abs().max().item() == 0.0

        l4_norm, _, _ = model(ids, r_burrow=4, reset_slot_v_before_read=False)
        l4_reset, _, _ = model(ids, r_burrow=4, reset_slot_v_before_read=True)
        assert (l4_norm - l4_reset).abs().max().item() > 1e-4


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_writable_slot_full_gradient_flow(grad_ckpt: bool) -> None:
    torch.manual_seed(61)
    model = Trapdoor24(_tiny_cfg("writable", grad_ckpt=grad_ckpt)).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    ids = torch.randint(2, 60, (2, 12))
    targets = torch.randint(2, 60, (2, 12))

    # Step 1 breaks zero-init on w_o; Step 2 must deliver non-zero grad to EVERY slot parameter!
    for step in range(2):
        opt.zero_grad()
        _, loss, _ = model(ids, targets=targets, r_burrow=4)
        assert loss is not None
        loss.backward()
        if step == 1:
            assert model.burrow_core is not None and model.burrow_core.slots is not None
            for name, p in model.burrow_core.slots.named_parameters():
                assert p.grad is not None and p.grad.abs().max().item() > 0.0, f"Zero grad on {name}"
        opt.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 parity test")
@pytest.mark.parametrize("mode", ["none", "readonly", "writable", "mlp_ctrl"])
def test_cuda_bf16_causality_isolation_and_cache_parity(mode: Trapdoor24SlotMode) -> None:
    torch.manual_seed(71)
    model = Trapdoor24(_tiny_cfg(mode)).to("cuda").eval()
    _activate_slot_outputs(model)
    prompt = torch.randint(2, 60, (1, 14), device="cuda")
    rb = 4

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        full_logits, _, _ = model(prompt, r_burrow=rb, intra_doc_mask=False)
        cache = Trapdoor24KVCache(model.cfg, batch_size=1, max_seq_len=32, dtype=torch.bfloat16, device="cuda")
        model(prompt[:, :-1], r_burrow=0, cache=cache)
        cached_last, _, _ = model(prompt[:, -1:], r_burrow=rb, cache=cache)
    # Dtype-appropriate BF16 tolerance
    assert (full_logits[:, -1:, :].float() - cached_last.float()).abs().max().item() < 0.05

    # Packed-doc isolation on CUDA BF16
    doc_a = torch.tensor([[5, 9, 12, 14, 18, 22, 27, 1, 30, 33, 36, 40, 44, 48, 52, 55]], device="cuda")
    doc_b = doc_a.clone()
    doc_b[0, :7] = torch.tensor([6, 10, 13, 15, 19, 23, 28], device="cuda")
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        la, _, _ = model(doc_a, r_burrow=rb, intra_doc_mask=True, use_flex_mask=False)
        lb, _, _ = model(doc_b, r_burrow=rb, intra_doc_mask=True, use_flex_mask=False)
    assert (la[:, 8:, :].float() - lb[:, 8:, :].float()).abs().max().item() < 0.05

    # Token-slot causality on CUDA BF16
    if mode in ("readonly", "writable"):
        delta = torch.full((model.cfg.n_slot_heads, model.cfg.n_slots, model.cfg.slot_head_dim), 2.5, device="cuda")
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            clean, _, _ = model(prompt, r_burrow=rb, intra_doc_mask=False)
            pert, _, _ = model(prompt, r_burrow=rb, intra_doc_mask=False, slot_init_perturb=(5, delta))
        diff = (pert.float() - clean.float()).abs()
        assert diff[:, 5, :].max().item() > 1e-2
        mask = torch.ones(14, dtype=torch.bool, device="cuda")
        mask[5] = False
        assert diff[:, mask, :].max().item() < 0.05
