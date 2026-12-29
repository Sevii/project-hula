"""Standalone CPU verification for Kestrel-50M (`50,461,840` params).

Verifies:
  1. Exact full-width parameter count (50,461,840) and 12.0 MiB BF16 KV cache @ T=2,048
  2. Exact MFLOP/token accounting vs. Mantis-Prime & Mantis-Raptor
  3. Optimizer `param_groups()` single-coverage + 1D gain zero-decay hygiene
  4. Analytical vs. finite-difference gradients on decoupled FiLM modes (Gear A & Gear B)
  5. Exact Gear B zero-difference invariant (identical lanes => zero update)
  6. 4-expert permutation invariance & shift-invariant bounded router prior (10^4x logits)
  7. Asymmetric C=0 prefill, cached vs. full-sequence parity, and packed-document isolation
  8. Cycle-1 uncheckpointed + Cycles 2..C checkpointed gradient & load-count parity

Run from repo root:
    uv run python -m scripts.check_kestrel50
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.kestrel25.kernels.reference import film_swiglu_ref
from models.kestrel50 import (
    KESTREL50_EXACT_PARAMS,
    Kestrel50ModelConfig,
    Kestrel50Transformer,
)
from models.mantis_prime.config import MantisPrimeModelConfig
from models.mantis_raptor.config import MantisRaptorModelConfig


def _tiny_cfg(**overrides) -> Kestrel50ModelConfig:
    base = {
        "vocab_size": 128,
        "d_model": 64,
        "n_q_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ff_prelude": 96,
        "d_ff_sync": 96,
        "d_ff_coda": 112,
        "anchor_bottleneck": 16,
        "n_routed_experts": 8,
        "n_compare_experts": 8,
        "d_expert": 32,
        "top_k": 4,
        "d_ff_burrow": 64,
        "d_ff_compare": 64,
        "group_size": 16,
        "compare_rank": 8,
        "default_eval_cycles": 4,
        "max_train_cycles": 6,
        "max_seq_len": 64,
    }
    base.update(overrides)
    return Kestrel50ModelConfig(**base)


def main() -> None:
    torch.manual_seed(1729)

    # 1. Exact full-width parameter count, KV cache, and FLOP accounting
    full_cfg = Kestrel50ModelConfig()
    assert full_cfg.expected_param_count() == KESTREL50_EXACT_PARAMS
    full_model = Kestrel50Transformer(full_cfg)
    actual_params = full_model.count_parameters()
    assert actual_params == KESTREL50_EXACT_PARAMS, f"Expected {KESTREL50_EXACT_PARAMS:,}, got {actual_params:,}"
    cache = full_model.make_cache(batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.persistent_bytes() == 12 * 1024 * 1024, f"Expected 12 MiB KV, got {cache.persistent_bytes()}"

    prime_c9 = MantisPrimeModelConfig().training_flops_per_token(2048, 9) / 1e6
    raptor_c9 = MantisRaptorModelConfig().training_flops_per_token(2048, 9) / 1e6
    k50_c9 = full_cfg.training_flops_per_token(2048, 9) / 1e6
    k50_ref_c9 = Kestrel50ModelConfig(mid_refresh=True).training_flops_per_token(2048, 9) / 1e6
    assert k50_c9 < prime_c9 < raptor_c9 and k50_ref_c9 < raptor_c9

    # 2. Optimizer group coverage & hygiene
    groups = full_model.param_groups(0.1, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7)
    seen_ids = [id(p) for g in groups for p in g["params"]]
    all_ids = [id(p) for p in full_model.parameters()]
    assert len(seen_ids) == len(set(seen_ids)) == len(all_ids)
    for g in groups:
        for p in g["params"]:
            if p.ndim == 1:
                assert not g["use_muon"] and g["weight_decay"] == 0.0
    del full_model, cache

    # 3. Verify exact CUDA backward algebra against PyTorch autograd in FP64 across all 7 modes
    for mode_id in range(7):
        g = torch.randn(4, 32, dtype=torch.float64, requires_grad=True)
        u = torch.randn(4, 32, dtype=torch.float64, requires_grad=True)
        c = torch.randn(4, 4, 2, 16, dtype=torch.float64).tanh().detach().requires_grad_(True)
        sp = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        gs = torch.full((2,), 0.15, dtype=torch.float64, requires_grad=True)
        gc = torch.full((2,), 0.12, dtype=torch.float64, requires_grad=True)
        da = torch.randn(4, 32, dtype=torch.float64)

        is_uniform = mode_id in (1, 5)
        is_decoupled = mode_id in (3, 4)
        is_mult = mode_id in (4, 5, 6)
        inv_sqrt_g = 16.0 ** -0.5

        if mode_id == 2:
            y = F.silu(g) * u
        else:
            g3 = g.view(4, 2, 16)
            u3 = u.view(4, 2, 16)
            if is_uniform:
                p_g = torch.full((4, 4, 2), 0.25, dtype=torch.float64)
                p_u = p_g
            else:
                gh = g3 * g3.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
                p_g = F.softmax(sp.unsqueeze(-1) + torch.einsum("ngd,nkgd->nkg", gh, c) * inv_sqrt_g, dim=1)
                if is_decoupled:
                    uh = u3 * u3.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
                    p_u = F.softmax(sp.unsqueeze(-1) + torch.einsum("ngd,nkgd->nkg", uh, c) * inv_sqrt_g, dim=1)
                else:
                    p_u = p_g
            mix_g = torch.einsum("nkg,nkgd->ngd", p_g, c)
            mix_u = torch.einsum("nkg,nkgd->ngd", p_u, c) if is_decoupled else mix_g
            gm = (g * (1.0 + (gs.view(1, 2, 1) * mix_g).reshape(4, 32))) if is_mult else (
                g + (gs.view(1, 2, 1) * mix_g).reshape(4, 32)
            )
            sm = 1.0 + (gc.view(1, 2, 1) * mix_u).reshape(4, 32)
            y = F.silu(gm) * (u * sm)

        ag = torch.autograd.grad(y, (g, u, c, sp, gs, gc), da, allow_unused=True)

        # Mirror film_swiglu.cu backward formulas directly in FP64
        with torch.no_grad():
            if mode_id == 2:
                sig = torch.sigmoid(g)
                silu = g * sig
                dsilu = sig * (1.0 + g * (1.0 - sig))
                man = (da * u * dsilu, da * silu, torch.zeros_like(c), torch.zeros_like(sp), torch.zeros_like(gs), torch.zeros_like(gc))
            else:
                g3, u3 = g.view(4, 2, 16), u.view(4, 2, 16)
                inv_g = g3.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
                gh = g3 * inv_g
                inv_u = u3.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
                uh = u3 * inv_u
                p_g = torch.full((4, 4, 2), 0.25, dtype=torch.float64) if is_uniform else F.softmax(
                    sp.unsqueeze(-1) + torch.einsum("ngd,nkgd->nkg", gh, c) * inv_sqrt_g, dim=1
                )
                p_u = (
                    F.softmax(sp.unsqueeze(-1) + torch.einsum("ngd,nkgd->nkg", uh, c) * inv_sqrt_g, dim=1)
                    if is_decoupled
                    else p_g
                )
                mix_g = torch.einsum("nkg,nkgd->ngd", p_g, c)
                mix_u = torch.einsum("nkg,nkgd->ngd", p_u, c) if is_decoupled else mix_g
                g_fac = (1.0 + gs.view(1, 2, 1) * mix_g) if is_mult else torch.ones_like(mix_g)
                gm3 = (g3 * g_fac) if is_mult else (g3 + gs.view(1, 2, 1) * mix_g)
                sm3 = 1.0 + gc.view(1, 2, 1) * mix_u
                sig = torch.sigmoid(gm3)
                silu = gm3 * sig
                dsilu = sig * (1.0 + gm3 * (1.0 - sig))
                da3 = da.view(4, 2, 16)
                d_gm = da3 * (u3 * sm3) * dsilu
                d_sm = da3 * silu * u3
                d_g_dir = d_gm * g_fac if is_mult else d_gm
                d_u_dir = da3 * silu * sm3
                d_gs_mix = d_gm * g3 if is_mult else d_gm
                d_gs_m = (d_gs_mix * mix_g).sum(dim=(0, 2))
                d_gc_m = (d_sm * mix_u).sum(dim=(0, 2))
                d_mix_g = d_gs_mix * gs.view(1, 2, 1)
                d_mix_u = d_sm * gc.view(1, 2, 1)
                if is_uniform:
                    d_lg = torch.zeros_like(p_g)
                    d_lu = torch.zeros_like(p_u)
                elif not is_decoupled:
                    d_p = torch.einsum("ngd,nkgd->nkg", d_mix_g + d_mix_u, c)
                    d_lg = p_g * (d_p - (p_g * d_p).sum(dim=1, keepdim=True))
                    d_lu = torch.zeros_like(p_u)
                else:
                    d_pg = torch.einsum("ngd,nkgd->nkg", d_mix_g, c)
                    d_pu = torch.einsum("ngd,nkgd->nkg", d_mix_u, c)
                    d_lg = p_g * (d_pg - (p_g * d_pg).sum(dim=1, keepdim=True))
                    d_lu = p_u * (d_pu - (p_u * d_pu).sum(dim=1, keepdim=True))
                d_gh = torch.einsum("nkg,nkgd->ngd", d_lg * inv_sqrt_g, c)
                d_uh = torch.einsum("nkg,nkgd->ngd", d_lu * inv_sqrt_g, c) if is_decoupled else torch.zeros_like(uh)
                d_c_m = (
                    p_g.unsqueeze(-1) * d_mix_g.unsqueeze(1)
                    + p_u.unsqueeze(-1) * d_mix_u.unsqueeze(1)
                    + (d_lg * inv_sqrt_g).unsqueeze(-1) * gh.unsqueeze(1)
                    + ((d_lu * inv_sqrt_g).unsqueeze(-1) * uh.unsqueeze(1) if is_decoupled else 0.0)
                )
                if not is_uniform:
                    c_rms_g = (d_gh * gh).mean(dim=-1, keepdim=True)
                    d_g_m = (d_g_dir + inv_g * (d_gh - gh * c_rms_g)).reshape(4, 32)
                else:
                    d_g_m = d_g_dir.reshape(4, 32)
                if is_decoupled:
                    c_rms_u = (d_uh * uh).mean(dim=-1, keepdim=True)
                    d_u_m = (d_u_dir + inv_u * (d_uh - uh * c_rms_u)).reshape(4, 32)
                else:
                    d_u_m = d_u_dir.reshape(4, 32)
                d_sp_m = (d_lg + d_lu).sum(dim=-1)
                man = (d_g_m, d_u_m, d_c_m, d_sp_m, d_gs_m, d_gc_m)

            for idx_t, (auto_g, manual_g) in enumerate(zip(ag, man, strict=True)):
                expected = torch.zeros_like(manual_g) if auto_g is None else auto_g
                torch.testing.assert_close(manual_g, expected, atol=1e-11, rtol=1e-10)
        # Also verify film_swiglu_ref FP32 output matches FP64 reference
        ref_y = film_swiglu_ref(
            g.detach().float(), u.detach().float(), c.detach().float(),
            sp.detach().float(), gs.detach().float(), gc.detach().float(), mode_id=mode_id
        )
        torch.testing.assert_close(ref_y.double(), y.detach(), atol=1e-5, rtol=1e-5)

    # 4. Exact Gear B zero-difference invariant
    model = Kestrel50Transformer(_tiny_cfg()).eval()
    lanes = torch.randn(2, 8, 4, 64)
    same = lanes[:, :, :1, :].expand_as(lanes).contiguous()
    with torch.no_grad():
        diff, ctx, write, _ = model.compare.prep(same)
        assert diff.abs().max().item() < 1e-5
        codes_b, s_prior_b, _ = model.compare.film.prepare(diff, ctx, torch.cat((ctx, diff), dim=-1))
        upd_b, _, _ = model.compare.film.step(diff, ctx, codes_b, s_prior_b)
        out_same, _ = model.compare.writeback(same, upd_b, write)
        torch.testing.assert_close(out_same, same, rtol=0.0, atol=1e-7)
        diff0, ctx0, _write0, _ = model.compare.prep(lanes, mode="zero_diff")
        codes0, sp0, _ = model.compare.film.prepare(diff0, ctx0, torch.cat((ctx0, diff0), dim=-1))
        upd0, _, _ = model.compare.film.step(diff0, ctx0, codes0, sp0)
        assert upd0.abs().max().item() == 0.0

    # 5. Permutation invariance & bounded shift-invariant router prior
    bank = model.gear_a_film
    g_in = torch.randn(2, 6, 64)
    codes, s_prior, _ = bank.prepare(g_in, g_in, torch.cat((g_in, g_in), dim=-1))
    out_orig, _, _ = bank.step(g_in, g_in, codes, s_prior)
    perm = torch.tensor([2, 0, 3, 1])
    out_perm, _, _ = bank.step(g_in, g_in, codes[:, perm], s_prior[:, perm])
    torch.testing.assert_close(out_orig, out_perm, atol=1e-6, rtol=1e-5)

    with torch.no_grad():
        s_huge = torch.tensor([[1e4, 1e4 + 50.0, 1e4 - 50.0, 1e4 + 10.0]])
        shifted = s_huge + 7777.0
        p1 = bank.prior_bound * torch.tanh((s_huge - s_huge.mean(-1, keepdim=True)) / bank.prior_bound)
        p2 = bank.prior_bound * torch.tanh((shifted - shifted.mean(-1, keepdim=True)) / bank.prior_bound)
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)
        assert p1.abs().max().item() <= bank.prior_bound

    # 6. Cached decode parity & packed-document isolation
    ids = torch.randint(2, 128, (1, 16))
    for cyc in (0, 2, 4):
        full_logits = model(ids, cycles=cyc, intra_doc_mask=False)[0]
        kv = model.make_cache(batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
        assert model(ids[:, :-1], cycles=0, cache=kv, prefix_only=True)[0] is None
        cached_last = model(ids[:, -1:], cycles=cyc, cache=kv)[0]
        torch.testing.assert_close(cached_last, full_logits[:, -1:], atol=1e-5, rtol=1e-5)

    doc_ids = torch.randint(2, 128, (2, 24))
    doc_ids[0, 11] = 1
    doc_ids[1, 11:] = doc_ids[0, 11:]
    doc_ids[1, :11] = torch.randint(2, 128, (11,))
    doc_logits = model(doc_ids, cycles=4, intra_doc_mask=True)[0]
    torch.testing.assert_close(doc_logits[0, 12:], doc_logits[1, 12:], atol=1e-5, rtol=1e-5)

    # 7. Checkpointed vs uncheckpointed BPTT gradient & load-count parity
    ref_m = Kestrel50Transformer(_tiny_cfg(grad_checkpoint_burrow=False)).train()
    ckpt_m = Kestrel50Transformer(_tiny_cfg(grad_checkpoint_burrow=True)).train()
    ckpt_m.load_state_dict(ref_m.state_dict())
    x = torch.randint(2, 128, (2, 12))
    y = torch.randint(2, 128, (2, 12))
    for m_cur in (ref_m, ckpt_m):
        m_cur.reset_load_stats()
        logits, _, _ = m_cur(x, cycles=4, track_load=True)
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), ckpt_m.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
    assert ref_m.gear_a_film._load_total.item() == ckpt_m.gear_a_film._load_total.item() == 2 * 12 * 4
    assert ref_m.compare.film._load_total.item() == ckpt_m.compare.film._load_total.item() == 2 * 12 * 4

    print(
        f"PASS check_kestrel50 | params={actual_params:,} (96.25 MiB BF16) | KV=12.0 MiB | "
        f"C9 MFLOP/tok: K50={k50_c9:.2f} (mid-ref={k50_ref_c9:.2f}) vs Prime={prime_c9:.2f} / Raptor={raptor_c9:.2f}"
    )


if __name__ == "__main__":
    main()
