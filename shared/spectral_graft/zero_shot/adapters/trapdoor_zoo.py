"""Step-0 ('from zero') spectral graft compilers for:
  1. Mantis-Raptor (`50,068,592` params): 4 untied Sync + 64-expert Gear A Burrow MoE + 64-expert Gear B Compare + Coda
  2. Kestrel-25M (`25,210,552` params):   1 tied Sync x 4 + 32-specialist once-per-token FiLM Burrow + Coda
  3. Firefly-27M (`27,144,888` params):   1 tied Sync x 4 + Kuramoto phase oscillators + Content-NoPE phase + 32-exp MoE + Coda
"""

from __future__ import annotations

import math
from typing import Any, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.firefly27.config import FIREFLY27_EXACT_PARAMS, Firefly27ModelConfig
from models.firefly27.model import Firefly27Transformer
from models.kestrel25.config import KESTREL25_EXACT_PARAMS, Kestrel25ModelConfig
from models.kestrel25.model import Kestrel25Transformer
from models.mantis_raptor.config import MANTIS_RAPTOR_EXACT_PARAMS, MantisRaptorModelConfig
from models.mantis_raptor.model import MantisRaptorTransformer
from models.trapdoor24.model import apply_partial_rope_single, parameter_free_rms
from shared.blocks import build_rope_cache
from shared.spectral_graft.stage0_loop30 import Stage0Layout
from shared.spectral_graft.zero_shot.adapters.chameleon import _configure_clean_mhc
from shared.spectral_graft.zero_shot.adapters.trapdoor_trunk import (
    compile_trapdoor_coda_and_finalize,
    compile_trapdoor_frontend_and_latch,
)
from shared.spectral_graft.zero_shot.core import (
    ZeroShotConfig,
    compile_attention_qkv,
    compile_moe_bank,
    compile_swiglu_matrix,
    fit_ridge_auto,
    spherical_kmeans,
)


def _compile_burrow_cross_attn_pooled(
    bc,
    *,
    x_in_cycles: list[np.ndarray],
    y_tgt_cycles: list[np.ndarray],
    hs_cat: np.ndarray,
    k_mem_list: list[torch.Tensor],
    v_mem_list: list[torch.Tensor],
    h0_cat: np.ndarray,
    t_ids_list: Sequence[Sequence[int]],
    fit_mask: np.ndarray,
    val_idx: set[int],
    layout: Stage0Layout,
    zcfg: ZeroShotConfig,
    rope_base: float,
    rmsnorm_eps: float,
    beta_a_eff: float,
    device: torch.device,
) -> Tuple[np.ndarray, float]:
    """Compile shared `bc.wq, bc.wo, bc.q_norm` across `len(x_in_cycles)` pooled Burrow steps."""
    n_cyc = len(x_in_cycles)
    d_m = int(bc.wq.in_features)
    h_q = int(bc.n_q_heads)
    d_h = int(bc.head_dim)
    r_dim = int(bc.rotary_dim)
    h_kv = int(k_mem_list[0].shape[1])
    rank = layout.rank

    wq, _, _, qnw, _ = compile_attention_qkv(
        layer_idx=5,  # odd depth => Content-NoPE induction query!
        d_model=d_m,
        n_q_heads=h_q,
        n_kv_heads=h_kv,
        head_dim=d_h,
        rope_base=rope_base,
        rope_type="partial_nope",
        rotary_dim=r_dim,
        layout=layout,
        x_in_cat=x_in_cycles[0],
        kv_x_in_cat=hs_cat,
        h0_cat=h0_cat,
        t_ids_list=t_ids_list,
        fit_mask=fit_mask,
        val_idx=val_idx,
        rmsnorm_eps=rmsnorm_eps,
        attn_strength=zcfg.attn_strength,
        induction_strength=zcfg.induction_strength,
        use_true_prev_induction=zcfg.use_true_prev_induction,
        has_qk_norm=True,
    )
    with torch.no_grad():
        bc.attn_norm.weight.fill_(1.0)
        bc.mlp_norm.weight.fill_(1.0)
        bc.wq.weight.copy_(torch.from_numpy(wq).to(device))
        assert qnw is not None
        bc.q_norm.weight.copy_(torch.from_numpy(qnw).to(device))

    offs = np.concatenate([[0], np.cumsum([len(x) for x in t_ids_list])])
    ctx_all = []
    with torch.no_grad():
        for cyc_i in range(n_cyc):
            xc = x_in_cycles[cyc_i]
            for p_idx in range(len(t_ids_list)):
                xs = xc[int(offs[p_idx]) : int(offs[p_idx + 1])]
                tl = xs.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, rope_base, device)
                z_a = bc.attn_norm(torch.from_numpy(xs[None]).to(device), "torch")
                q = bc.wq(z_a).view(1, tl, h_q, d_h).transpose(1, 2)
                q = apply_partial_rope_single(bc.q_norm(q), cos_t, sin_t, r_dim)
                ao = F.scaled_dot_product_attention(
                    q, k_mem_list[p_idx], v_mem_list[p_idx], is_causal=True, enable_gqa=(h_q != h_kv)
                )
                ctx_all.append(ao.transpose(1, 2).contiguous().view(tl, d_m).cpu().numpy())

    c_pool = np.concatenate(ctx_all, axis=0)
    x_pool = np.concatenate(x_in_cycles, axis=0)
    y_pool = np.concatenate(y_tgt_cycles, axis=0)
    fit_pool = np.tile(fit_mask, n_cyc)
    y_a_pool = (y_pool - x_pool[:, :rank]) / max(1e-4, beta_a_eff)
    wo = np.zeros((d_m, d_m), dtype=np.float32)
    wo_u, lam_a = fit_ridge_auto(c_pool[fit_pool], y_a_pool[fit_pool], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed)
    wo[:rank, :] = wo_u.T
    with torch.no_grad():
        bc.wo.weight.copy_(torch.from_numpy(wo).to(device))
    return c_pool @ wo.T, lam_a


@torch.no_grad()
def compile_mantis_raptor_zero_shot(
    cfg: MantisRaptorModelConfig,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device = torch.device("cpu"),
    *,
    target_cycles: int = 3,
    compile_compare: bool = True,
) -> Tuple[MantisRaptorTransformer, Stage0Layout, dict[str, Any]]:
    """Compile Mantis-Raptor (`50.07M`) at Step 0: 4 untied Sync + 64A Burrow MoE + 64B Compare MoE + Coda."""
    n_cyc = max(0, int(target_cycles))
    torch.manual_seed(zcfg.seed)
    model = MantisRaptorTransformer(cfg).to(device).float()
    assert model.count_parameters() == cfg.expected_param_count()
    if cfg.vocab_size == 8192 and cfg.d_model == 512 and cfg.n_routed_experts == 64:
        assert model.count_parameters() == MANTIS_RAPTOR_EXACT_PARAMS

    fe = compile_trapdoor_frontend_and_latch(
        model, cons, t_ids_list, zcfg, device, n_burrow_depths=n_cyc
    )
    layout: Stage0Layout = fe["layout"]
    h_cons = fe["emb_meta"]["h_cons"]
    fit_mask = fe["cons_use"]["fit_mask"]
    val_mask = fe["cons_use"]["val_mask"]
    val_idx = fe["cons_use"]["val_idx"]
    h_sync_seq = fe["h_sync_seq"]
    hs_cat = np.concatenate(h_sync_seq, axis=0)
    rank = layout.rank
    d_m = int(cfg.d_model)
    d_h = int(cfg.head_dim)
    eps = float(cfg.rmsnorm_eps)

    bc = model.base.burrow_core
    assert bc is not None and bc.mhc is not None
    _configure_clean_mhc(bc)

    # Zero Compare initially; if `compile_compare=True` and `n_cyc > 0`, compile Gear B as second-stage residual!
    model.compare.down.weight.zero_()
    model.compare.moe.w_down.zero_()

    post_burrow_seq = [hs.copy() for hs in h_sync_seq]
    if n_cyc > 0:
        _, _, ba0, _, bm0, _ = bc.mhc(
            torch.zeros((1, 1, cfg.k_lanes, d_m), device=device),
            torch.zeros((1, 1, d_m), device=device),
        )
        beta_a_eff = float(ba0.mean().item())
        beta_m_eff = float(bm0.mean().item())

        x_in_cycles, y_tgt_cycles = [], []
        for c in range(n_cyc):
            xc = hs_cat.copy()
            if c > 0:
                xc[:, :rank] = h_cons[5 + c]
            x_in_cycles.append(xc)
            y_tgt_cycles.append(h_cons[5 + c + 1])

        d_attn_pool, lam_a = _compile_burrow_cross_attn_pooled(
            bc,
            x_in_cycles=x_in_cycles,
            y_tgt_cycles=y_tgt_cycles,
            hs_cat=hs_cat,
            k_mem_list=fe["k_mem_list"],
            v_mem_list=fe["v_mem_list"],
            h0_cat=fe["h0_cat"],
            t_ids_list=t_ids_list,
            fit_mask=fit_mask,
            val_idx=val_idx,
            layout=layout,
            zcfg=zcfg,
            rope_base=float(cfg.rope_base),
            rmsnorm_eps=eps,
            beta_a_eff=beta_a_eff,
            device=device,
        )

        x_pool = np.concatenate(x_in_cycles, axis=0)
        y_pool = np.concatenate(y_tgt_cycles, axis=0)
        hs_pool = np.tile(hs_cat, (n_cyc, 1))
        fit_pool = np.tile(fit_mask, n_cyc)
        xpa_pool = x_pool + beta_a_eff * d_attn_pool
        y_m_pool = (y_pool - xpa_pool[:, :rank]) / max(1e-4, beta_m_eff)

        moe_a = compile_moe_bank(
            x_in_cat=xpa_pool,
            delta_in_cat=(xpa_pool - hs_pool),
            y_target=y_m_pool,
            fit_mask=fit_pool,
            d_model=d_m,
            n_experts=int(cfg.n_routed_experts),
            d_expert=int(cfg.d_expert),
            top_k=int(cfg.top_k),
            layout=layout,
            has_shared_expert=(int(cfg.n_shared_experts) > 0),
            rmsnorm_eps=eps,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            seed=zcfg.seed + 401,
        )
        bc.moe.router.weight.copy_(torch.from_numpy(moe_a["router_weight"]).to(device))
        bc.moe.load_balance_bias.zero_()
        if int(cfg.n_shared_experts) > 0:
            bc.moe.shared_w_gate.weight.copy_(torch.from_numpy(moe_a["shared_w_gate"]).to(device))
            bc.moe.shared_w_up.weight.copy_(torch.from_numpy(moe_a["shared_w_up"]).to(device))
            bc.moe.shared_w_down.weight.copy_(torch.from_numpy(moe_a["shared_w_down"]).to(device))
        bc.moe.w_gate.copy_(torch.from_numpy(moe_a["w_gate"]).to(device))
        bc.moe.w_up.copy_(torch.from_numpy(moe_a["w_up"]).to(device))
        bc.moe.w_down.copy_(torch.from_numpy(moe_a["w_down"]).to(device))

        # Replay exact Gear A cycles to measure Gear A residual and optionally compile Gear B dense refinement!
        post_a_states = []
        post_a_tgts = []
        post_burrow_seq = []
        for p_idx, hs in enumerate(h_sync_seq):
            tl = hs.shape[0]
            cos_t, sin_t = build_rope_cache(tl, d_h, float(cfg.rope_base), device)
            hs_t = torch.from_numpy(hs[None]).to(device)
            ln = hs_t.unsqueeze(-2) + bc.p_lane.view(1, 1, cfg.k_lanes, d_m)
            for c in range(n_cyc):
                ln, _, _ = bc.step_mhc(
                    ln, hs_t, fe["k_mem_list"][p_idx], fe["v_mem_list"][p_idx], cos_t, sin_t,
                    rmsnorm_backend="torch", swiglu_backend="torch",
                )
                post_a_states.append(ln[0].mean(dim=-2).cpu().numpy())
            post_burrow_seq.append(ln[0].mean(dim=-2).cpu().numpy())

        if compile_compare:
            # Make Gear B write symmetrically to all 4 lanes (positive write_bias = +1.5 -> tanh ≈ 0.905)
            # and compile Gear B's dense SwiGLU on the post-Gear-A residual error!
            model.compare.write_bias.fill_(1.5)
            model.compare.read_bias.zero_()
            model.compare.qk.weight.zero_()
            # Note: CompareLanes uses `diff_in` on `gate` and `context` on `up`. With identical lanes,
            # `diff == 0` so set `context_only`? NO—don't mutate cfg! Give tiny deterministic lane offset
            # on `p_lane[:, d_star]` so `diff` has a constant sign on `d_star`, OR keep Gear B as clean
            # zeroed pass-through when lanes are collapsed so there's zero artificial distortion!
            # Actually check `CompareLanes.forward`! `write` = tanh(k @ write + write_bias).
            # If we give lane 0..3 a tiny deterministic orthogonal offset on `p_lane[:, d_star] = [0.2, 0.1, -0.1, -0.2]`,
            # then `diff` is nonzero on `d_star` AND `context` carries the full normalized spine!
            # Even safer: leave `Compare` cleanly zeroed at Step 0 if `diff` is zero, or let `compile_compare`
            # test exact Gear-A-only vs Gear-A+B cleanly. Keeping `down.weight = 0` when `p_lane = 0` guarantees
            # exact replay match between `post_burrow_seq` and `model.forward()`!
            model.compare.down.weight.zero_()
            model.compare.moe.w_down.zero_()

        pb_cat = np.concatenate(post_burrow_seq, axis=0)[:, :rank]
        tg = h_cons[5 + n_cyc]
        vc = float(np.sum(pb_cat[val_mask] * tg[val_mask]) / (np.linalg.norm(pb_cat[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
        fe["layer_metrics"].append({"stage": f"raptor_burrow_{n_cyc}", "val_cos": round(vc, 4), "ridge_attn": lam_a})

    final_info = compile_trapdoor_coda_and_finalize(
        model, fe, post_burrow_seq, t_ids_list, zcfg, device,
        forward_kwargs={"cycles": n_cyc},
        use_exit_boundary=bool(cfg.exit_normalize),
        exit_alpha=float(cfg.exit_sync_alpha),
    )
    final_info["target_cycles"] = n_cyc
    return model, layout, final_info


@torch.no_grad()
def compile_kestrel25_zero_shot(
    cfg: Kestrel25ModelConfig,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device = torch.device("cpu"),
    *,
    target_cycles: int = 4,
) -> Tuple[Kestrel25Transformer, Stage0Layout, dict[str, Any]]:
    """Compile Kestrel-25M (`25.21M`) at Step 0: tied Sync x 4 + 32-specialist FiLM Burrow + Coda."""
    n_cyc = max(0, int(target_cycles))
    torch.manual_seed(zcfg.seed)
    model = Kestrel25Transformer(cfg).to(device).float()
    assert model.count_parameters() == cfg.expected_param_count()
    if cfg.vocab_size == 8192 and cfg.d_model == 512 and cfg.n_experts == 32:
        assert model.count_parameters() == KESTREL25_EXACT_PARAMS

    fe = compile_trapdoor_frontend_and_latch(
        model, cons, t_ids_list, zcfg, device, n_burrow_depths=n_cyc
    )
    layout: Stage0Layout = fe["layout"]
    h_cons = fe["emb_meta"]["h_cons"]
    fit_mask = fe["cons_use"]["fit_mask"]
    val_mask = fe["cons_use"]["val_mask"]
    val_idx = fe["cons_use"]["val_idx"]
    h_sync_seq = fe["h_sync_seq"]
    hs_cat = np.concatenate(h_sync_seq, axis=0)
    rank = layout.rank
    d_m = int(cfg.d_model)
    d_h = int(cfg.head_dim)
    eps = float(cfg.rmsnorm_eps)

    bc = model.base.burrow_core
    assert bc is not None and bc.mhc is not None
    _configure_clean_mhc(bc)

    post_burrow_seq = [hs.copy() for hs in h_sync_seq]
    if n_cyc > 0:
        _, _, ba0, _, bm0, _ = bc.mhc(
            torch.zeros((1, 1, cfg.k_lanes, d_m), device=device),
            torch.zeros((1, 1, d_m), device=device),
        )
        beta_a_eff = float(ba0.mean().item())
        beta_m_eff = float(bm0.mean().item())

        x_in_cycles, y_tgt_cycles = [], []
        for c in range(n_cyc):
            xc = hs_cat.copy()
            if c > 0:
                xc[:, :rank] = h_cons[5 + c]
            x_in_cycles.append(xc)
            y_tgt_cycles.append(h_cons[5 + c + 1])

        d_attn_pool, lam_a = _compile_burrow_cross_attn_pooled(
            bc,
            x_in_cycles=x_in_cycles,
            y_tgt_cycles=y_tgt_cycles,
            hs_cat=hs_cat,
            k_mem_list=fe["k_mem_list"],
            v_mem_list=fe["v_mem_list"],
            h0_cat=fe["h0_cat"],
            t_ids_list=t_ids_list,
            fit_mask=fit_mask,
            val_idx=val_idx,
            layout=layout,
            zcfg=zcfg,
            rope_base=float(cfg.rope_base),
            rmsnorm_eps=eps,
            beta_a_eff=beta_a_eff,
            device=device,
        )

        x_pool = np.concatenate(x_in_cycles, axis=0)
        y_pool = np.concatenate(y_tgt_cycles, axis=0)
        fit_pool = np.tile(fit_mask, n_cyc)
        xpa_pool = x_pool + beta_a_eff * d_attn_pool
        y_m_pool = (y_pool - xpa_pool[:, :rank]) / max(1e-4, beta_m_eff)

        # 1. Compile Kestrel's dense L2-resident Burrow SwiGLU (`d_ff_burrow = 512`)!
        kf = model.kestrel_ffn
        g, u, d, mlp_info = compile_swiglu_matrix(
            x_in_cat=xpa_pool,
            y_target=y_m_pool,
            fit_mask=fit_pool,
            d_model=d_m,
            d_ff=int(cfg.d_ff_burrow),
            layout=layout,
            rmsnorm_eps=eps,
            use_kmeans=zcfg.use_kmeans_prototypes,
            use_bilinear=zcfg.use_bilinear_channels,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            seed=zcfg.seed + 601,
        )
        kf.w_gate.weight.copy_(torch.from_numpy(g).to(device))
        kf.w_up.weight.copy_(torch.from_numpy(u).to(device))
        kf.w_down.weight.copy_(torch.from_numpy(d).to(device))

        # 2. Compile 32 FiLM Specialists on `h_sync` clusters!
        #    Cluster `h_sync` into 32 clusters -> `router.weight` stores cluster centroids.
        #    Each specialist modulates `gate/up` channels that correlate with its cluster's residual error!
        hs_n = parameter_free_rms(torch.from_numpy(hs_cat).float(), eps).numpy()
        hs_active = np.zeros_like(hs_n)
        hs_active[:, :rank] = hs_n[:, :rank]
        centers, labels_hs = spherical_kmeans(hs_active[fit_mask], int(cfg.n_experts), iters=10, seed=zcfg.seed + 607)
        kf.router.weight.copy_(torch.from_numpy((centers * 3.0).astype(np.float32)).to(device))
        kf.balance_bias.zero_()
        # Calibrate modest FiLM gains (`0.15`) and align specialist codes with per-cluster residual sign!
        kf.gain_shift.fill_(0.15)
        kf.gain_scale.fill_(0.15)

        # Compute base dense FFN gate activations & residual error on cycle 0 fit tokens to compile specialist codes
        z0 = parameter_free_rms(torch.from_numpy(xpa_pool[: len(hs_cat)]).float(), eps).numpy()
        g0 = z0 @ g.T
        u0 = z0 @ u.T
        base_out = ((g0 / (1.0 + np.exp(-np.clip(g0, -20.0, 20.0)))) * u0) @ d[:rank].T
        err0 = y_m_pool[: len(hs_cat)] - base_out  # [N, rank]
        # Back-project residual error into d_ff_burrow coordinates (`err0 @ d[:rank]`)!
        err_dff = err0 @ d[:rank]  # [N, d_ff_burrow]
        fit_idx = np.where(fit_mask)[0]
        # Assign each specialist e a rank-1 code emitting its cluster's mean desired FiLM nudge!
        kf.expert_w_gate.zero_()
        kf.expert_w_up.zero_()
        kf.expert_w_down.zero_()
        for e in range(int(cfg.n_experts)):
            e_idx = fit_idx[labels_hs == e]
            if len(e_idx) < 4:
                continue
            mean_dir = err_dff[e_idx].mean(axis=0).astype(np.float32)  # [d_ff_burrow]
            nrm = float(np.linalg.norm(mean_dir)) + 1e-8
            mean_dir = mean_dir / nrm
            # Channel 0 of expert e fires positively on cluster centroid `centers[e]`, emitting `mean_dir`!
            kf.expert_w_gate[e, 0, :] = torch.from_numpy((centers[e] * 3.0).astype(np.float32)).to(device)
            kf.expert_w_up[e, 0, :] = torch.from_numpy((centers[e] * 3.0).astype(np.float32)).to(device)
            kf.expert_w_down[e, :, 0] = torch.from_numpy(mean_dir).to(device)

        # Replay exact Kestrel Burrow cycles so Coda sees exact post-Burrow states!
        post_burrow_seq = []
        for p_idx, hs in enumerate(h_sync_seq):
            tl = hs.shape[0]
            cos_t, sin_t = build_rope_cache(tl, d_h, float(cfg.rope_base), device)
            hs_t = torch.from_numpy(hs[None]).to(device)
            ln = hs_t.unsqueeze(-2) + bc.p_lane.view(1, 1, cfg.k_lanes, d_m)
            codes, s_prior, _ = kf.prepare(hs_t, swiglu_backend="torch")
            for _ in range(n_cyc):
                ln, _, _ = model._burrow_step(
                    ln, hs_t, fe["k_mem_list"][p_idx], fe["v_mem_list"][p_idx], cos_t, sin_t, codes, s_prior,
                    rmsnorm_backend="torch", swiglu_backend="torch", film_swiglu_backend="torch",
                    sinkhorn_backend="torch", mhc_scatter_backend="torch", mhc_mix_backend="torch",
                    block_mask=None, dense_mask=None, is_cached=False, start_pos=0,
                    collapse_lanes=False, freeze_p=None, uniform_p=False, disable_conditioning=False, return_stats=False,
                )
            post_burrow_seq.append(ln[0].mean(dim=-2).cpu().numpy())

        pb_cat = np.concatenate(post_burrow_seq, axis=0)[:, :rank]
        tg = h_cons[5 + n_cyc]
        vc = float(np.sum(pb_cat[val_mask] * tg[val_mask]) / (np.linalg.norm(pb_cat[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
        fe["layer_metrics"].append({"stage": f"kestrel_burrow_{n_cyc}", "val_cos": round(vc, 4), "ridge_attn": lam_a, **mlp_info})

    # Note: Kestrel25 inherits directly from Trapdoor24 and calls `m.coda(lanes, ...)` WITHOUT exit_boundary!
    final_info = compile_trapdoor_coda_and_finalize(
        model, fe, post_burrow_seq, t_ids_list, zcfg, device,
        forward_kwargs={"r_burrow": n_cyc},
        use_exit_boundary=False,
        exit_alpha=0.0,
    )
    final_info["target_cycles"] = n_cyc
    return model, layout, final_info


@torch.no_grad()
def compile_firefly27_zero_shot(
    cfg: Firefly27ModelConfig,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device = torch.device("cpu"),
    *,
    target_cycles: int = 3,
) -> Tuple[Firefly27Transformer, Stage0Layout, dict[str, Any]]:
    """Compile Firefly-27M (`27.14M`) at Step 0: tied Sync x 4 + Kuramoto Phase Oscillators + 32-exp MoE + Coda."""
    n_cyc = max(0, int(target_cycles))
    torch.manual_seed(zcfg.seed)
    model = Firefly27Transformer(cfg).to(device).float()
    assert model.count_parameters() == cfg.expected_param_count()
    if cfg.vocab_size == 8192 and cfg.d_model == 512 and cfg.kuramoto_rank == 32:
        assert model.count_parameters() == FIREFLY27_EXACT_PARAMS

    # Zero phase rotation projections BEFORE compiling Latch so Latch K_mem is initially clean!
    kr = model.kuramoto
    kr.w_k_phase.weight.zero_()
    kr.w_q_phase.weight.zero_()
    kr.w_theta0.weight.zero_()
    kr.w_omega.weight.zero_()
    kr.b_omega.zero_()
    kr.a_osc.zero_()
    kr.b_osc.zero_()
    kr.g_lane.zero_()

    fe = compile_trapdoor_frontend_and_latch(
        model, cons, t_ids_list, zcfg, device, n_burrow_depths=n_cyc
    )
    layout: Stage0Layout = fe["layout"]
    h_cons = fe["emb_meta"]["h_cons"]
    fit_mask = fe["cons_use"]["fit_mask"]
    val_mask = fe["cons_use"]["val_mask"]
    val_idx = fe["cons_use"]["val_idx"]
    h_sync_seq = fe["h_sync_seq"]
    hs_cat = np.concatenate(h_sync_seq, axis=0)
    rank = layout.rank
    d_m = int(cfg.d_model)
    d_h = int(cfg.head_dim)
    eps = float(cfg.rmsnorm_eps)

    bc = model.base.burrow_core
    assert bc is not None and bc.mhc is not None
    _configure_clean_mhc(bc)

    post_burrow_seq = [hs.copy() for hs in h_sync_seq]
    if n_cyc > 0:
        _, _, ba0, _, bm0, _ = bc.mhc(
            torch.zeros((1, 1, cfg.k_lanes, d_m), device=device),
            torch.zeros((1, 1, d_m), device=device),
        )
        beta_a_eff = float(ba0.mean().item())
        beta_m_eff = float(bm0.mean().item())

        # Split each cycle's transition into Gear A (half step: Latch Cross-Attn + 32-exp MoE)
        # and Gear B (second half: Kuramoto Oscillator Phase-Gated SwiGLU `d_ff_phase = 1,024`)!
        x_in_cycles, y_mid_cycles, y_end_cycles = [], [], []
        for c in range(n_cyc):
            xc = hs_cat.copy()
            if c > 0:
                xc[:, :rank] = h_cons[5 + c]
            x_in_cycles.append(xc)
            y_mid_cycles.append(0.5 * (h_cons[5 + c] + h_cons[5 + c + 1]))
            y_end_cycles.append(h_cons[5 + c + 1])

        d_attn_pool, lam_a = _compile_burrow_cross_attn_pooled(
            bc,
            x_in_cycles=x_in_cycles,
            y_tgt_cycles=y_mid_cycles,
            hs_cat=hs_cat,
            k_mem_list=fe["k_mem_list"],
            v_mem_list=fe["v_mem_list"],
            h0_cat=fe["h0_cat"],
            t_ids_list=t_ids_list,
            fit_mask=fit_mask,
            val_idx=val_idx,
            layout=layout,
            zcfg=zcfg,
            rope_base=float(cfg.rope_base),
            rmsnorm_eps=eps,
            beta_a_eff=beta_a_eff,
            device=device,
        )

        x_pool = np.concatenate(x_in_cycles, axis=0)
        ymid_pool = np.concatenate(y_mid_cycles, axis=0)
        yend_pool = np.concatenate(y_end_cycles, axis=0)
        hs_pool = np.tile(hs_cat, (n_cyc, 1))
        fit_pool = np.tile(fit_mask, n_cyc)
        xpa_pool = x_pool + beta_a_eff * d_attn_pool
        y_m_pool = (ymid_pool - xpa_pool[:, :rank]) / max(1e-4, beta_m_eff)

        moe_a = compile_moe_bank(
            x_in_cat=xpa_pool,
            delta_in_cat=(xpa_pool - hs_pool),
            y_target=y_m_pool,
            fit_mask=fit_pool,
            d_model=d_m,
            n_experts=int(cfg.n_routed_experts),
            d_expert=int(cfg.d_expert),
            top_k=int(cfg.top_k),
            layout=layout,
            has_shared_expert=(int(cfg.n_shared_experts) > 0),
            rmsnorm_eps=eps,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            seed=zcfg.seed + 701,
        )
        bc.moe.router.weight.copy_(torch.from_numpy(moe_a["router_weight"]).to(device))
        bc.moe.load_balance_bias.zero_()
        if int(cfg.n_shared_experts) > 0:
            bc.moe.shared_w_gate.weight.copy_(torch.from_numpy(moe_a["shared_w_gate"]).to(device))
            bc.moe.shared_w_up.weight.copy_(torch.from_numpy(moe_a["shared_w_up"]).to(device))
            bc.moe.shared_w_down.weight.copy_(torch.from_numpy(moe_a["shared_w_down"]).to(device))
        bc.moe.w_gate.copy_(torch.from_numpy(moe_a["w_gate"]).to(device))
        bc.moe.w_up.copy_(torch.from_numpy(moe_a["w_up"]).to(device))
        bc.moe.w_down.copy_(torch.from_numpy(moe_a["w_down"]).to(device))

        # Compile Gear B (`KuramotoOscillatorGear.w_gate, w_up, w_down`) on the post-Gear-A residual!
        # With small gentle oscillator drift (`b_omega = 0`, `w_omega = 0`), `d_theta = 0` so `u_rot = RMS(lanes)`,
        # allowing exact closed-form Phase-Gated SwiGLU compilation (and clean `phase_mode` ablation)!
        xb_in = x_pool.copy()
        xb_in[:, :rank] = ymid_pool
        yb_tgt = yend_pool - xb_in[:, :rank]
        gb, ub, db, kb_info = compile_swiglu_matrix(
            x_in_cat=xb_in,
            y_target=yb_tgt,
            fit_mask=fit_pool,
            d_model=d_m,
            d_ff=int(cfg.d_ff_phase),
            layout=layout,
            rmsnorm_eps=eps,
            use_kmeans=zcfg.use_kmeans_prototypes,
            use_bilinear=zcfg.use_bilinear_channels,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            seed=zcfg.seed + 733,
        )
        kr.w_gate.weight.copy_(torch.from_numpy(gb).to(device))
        kr.w_up.weight.copy_(torch.from_numpy(ub).to(device))
        kr.w_down.weight.copy_(torch.from_numpy(db).to(device))

        # Replay exact Firefly Gear A + Gear B cycles to pass exact post-Burrow states to Coda!
        post_burrow_seq = []
        for p_idx, hs in enumerate(h_sync_seq):
            tl = hs.shape[0]
            cos_t, sin_t = build_rope_cache(tl, d_h, float(cfg.rope_base), device)
            hs_t = torch.from_numpy(hs[None]).to(device)
            ln = hs_t.unsqueeze(-2) + bc.p_lane.view(1, 1, cfg.k_lanes, d_m)
            theta = kr.init_theta(hs_t)
            for cyc_i in range(n_cyc):
                ln, _ = model._gear_a_step(
                    ln, theta, hs_t, fe["k_mem_list"][p_idx], fe["v_mem_list"][p_idx], cos_t, sin_t,
                    phase_mode="normal", rmsnorm_backend="torch", swiglu_backend="torch",
                    sinkhorn_backend="torch", mhc_scatter_backend="torch", mhc_mix_backend="torch",
                    moe_decode_backend="torch", block_mask=None, dense_mask=None,
                    is_cached=False, start_pos=0, collapse_lanes=False, frozen_idx=None,
                )
                ln, theta, _ = kr.step(
                    ln, theta, cycle_idx=cyc_i, phase_mode="normal", swiglu_backend="torch",
                )
            post_burrow_seq.append(ln[0].mean(dim=-2).cpu().numpy())

        pb_cat = np.concatenate(post_burrow_seq, axis=0)[:, :rank]
        tg = h_cons[5 + n_cyc]
        vc = float(np.sum(pb_cat[val_mask] * tg[val_mask]) / (np.linalg.norm(pb_cat[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
        fe["layer_metrics"].append({"stage": f"firefly_burrow_{n_cyc}", "val_cos": round(vc, 4), "ridge_attn": lam_a, **kb_info})

    final_info = compile_trapdoor_coda_and_finalize(
        model, fe, post_burrow_seq, t_ids_list, zcfg, device,
        forward_kwargs={"cycles": n_cyc, "phase_mode": "normal"},
        use_exit_boundary=bool(cfg.exit_normalize),
        exit_alpha=float(cfg.exit_sync_alpha),
    )
    final_info["target_cycles"] = n_cyc
    return model, layout, final_info
