"""Step-0 ('from zero') spectral graft compiler for Shrew-16M (`16,617,216` params).

Topology:
  d_model = 384, d_ff = 768, 6Q/2KV (head_dim = 64, kv_dim = 128 < rank!), Full RoPE.
  1 dense Prelude -> 2 shared Micro-MoE Core blocks (1 shared + 16 routed, d_expert = 256, top-2) x R loops
  (anchored via ConvexAnchorGate) -> 1 dense Coda -> final_norm -> tied LM head.
  NOTE: Shrew-16M requires `n_passes >= 1` (`R >= 1`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.shrew16.config import SHREW16_EXACT_PARAMS, Shrew16ModelConfig
from models.shrew16.model import Shrew16Transformer
from shared.blocks import build_rope_cache
from shared.spectral_graft.stage0_loop30 import Stage0Layout
from shared.spectral_graft.zero_shot.adapters.dense_seq import (
    _apply_last_layer_cancel_rows,
    _install_final_norm_initial,
    build_tied_embedding_matrix,
    calibrate_final_norm_2d,
)
from shared.spectral_graft.zero_shot.core import (
    ZeroShotConfig,
    compile_attention_qkv,
    compile_moe_bank,
    compile_swiglu_matrix,
    fit_ridge_auto,
    make_zero_shot_layout,
)


@torch.no_grad()
def compile_shrew16_zero_shot(
    cfg: Shrew16ModelConfig,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device = torch.device("cpu"),
    *,
    target_passes: int = 2,
    zero_core: bool = False,
) -> Tuple[Shrew16Transformer, Stage0Layout, dict[str, Any]]:
    """Compile Shrew-16M (`d=384`) at Step 0 with k-means-routed 16-expert Micro-MoE core.

    `target_passes`: number of core loops `R` (`>= 1`) whose `2*R` depth steps are pooled when
    solving the 2 shared core blocks (so `n_eff = 1 + 2*target_passes + 1`).
    `zero_core=True`: compiles Prelude + Coda only and zeroes Core outputs (0-core control!).
    """
    n_passes = max(1, int(target_passes))
    n_eff = len(range(cfg.n_prelude_blocks)) + n_passes * cfg.n_core_blocks + cfg.n_coda_blocks
    # Resample cons["H_cons"] onto n_eff + 1 if needed
    h_orig = cons["H_cons"]
    if len(h_orig) != n_eff + 1:
        n_src = len(h_orig) - 1
        h_grid = []
        for s in range(n_eff + 1):
            f = s * n_src / float(n_eff)
            l0 = int(math.floor(f))
            l1 = min(n_src, l0 + 1)
            a = f - l0
            h_grid.append(
                h_orig[l1 if s == n_eff else l0]
                if (s == n_eff or l0 == l1)
                else ((1.0 - a) * h_orig[l0] + a * h_orig[l1]).astype(np.float32)
            )
        cons_use = dict(cons)
        cons_use["H_cons"] = h_grid
    else:
        cons_use = cons

    layout = make_zero_shot_layout(cfg.d_model, zcfg.rank, zcfg.readout_mode, b0=zcfg.b0)
    d_m, d_h = cfg.d_model, cfg.head_dim
    h_q, h_kv = cfg.n_q_heads, cfg.n_kv_heads
    rank = layout.rank

    torch.manual_seed(zcfg.seed)
    model = Shrew16Transformer(cfg).to(device).float()
    if cfg.mode == "shrew16" and cfg.d_model == 384 and cfg.d_ff == 768:
        assert model.count_parameters() == SHREW16_EXACT_PARAMS

    rng = np.random.default_rng(zcfg.seed + 19)
    emb_meta = build_tied_embedding_matrix(
        vocab_size=cfg.vocab_size,
        d_model=d_m,
        layout=layout,
        cons=cons_use,
        zcfg=zcfg,
        n_layers=n_eff,
        rmsnorm_eps=cfg.rmsnorm_eps,
        rng=rng,
    )
    tok_emb = emb_meta["tok_emb"]
    h_cons = emb_meta["h_cons"]
    h_readout_shared_use = emb_meta["h_readout_shared_use"]

    fit_mask = cons_use["fit_mask"]
    val_mask = cons_use["val_mask"]
    val_idx = cons_use["val_idx"]
    x_clean: list[np.ndarray] = [tok_emb[np.array(ids, dtype=np.int64)].copy() for ids in t_ids_list]
    h0_cat = np.concatenate(x_clean, axis=0)[:, :rank].copy()
    layer_metrics: list[dict[str, Any]] = []

    def _compile_dense_blk(blk, depth_idx: int, x_seq: list[np.ndarray], is_last: bool) -> list[np.ndarray]:
        x_in = np.concatenate(x_seq, axis=0)
        xu = x_in[:, :rank]
        wq, wk, wv, _, _ = compile_attention_qkv(
            layer_idx=depth_idx,
            d_model=d_m,
            n_q_heads=h_q,
            n_kv_heads=h_kv,
            head_dim=d_h,
            rope_base=cfg.rope_base,
            rope_type="full",
            rotary_dim=None,
            layout=layout,
            x_in_cat=x_in,
            h0_cat=h0_cat,
            t_ids_list=t_ids_list,
            fit_mask=fit_mask,
            val_idx=val_idx,
            rmsnorm_eps=cfg.rmsnorm_eps,
            attn_strength=zcfg.attn_strength,
            induction_strength=zcfg.induction_strength,
            use_true_prev_induction=zcfg.use_true_prev_induction,
        )
        with torch.no_grad():
            blk.attn_norm.weight.fill_(1.0)
            blk.mlp_norm.weight.fill_(1.0)
            blk.wq.weight.copy_(torch.from_numpy(wq))
            blk.wk.weight.copy_(torch.from_numpy(wk))
            blk.wv.weight.copy_(torch.from_numpy(wv))

        ctx_l = []
        with torch.no_grad():
            for xs in x_seq:
                tl = xs.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                z_t = blk.attn_norm(torch.from_numpy(xs[None]).to(device), backend="torch")
                q, k, v = blk.project_qkv(z_t, cos_t, sin_t, "torch")
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                ctx_l.append(ao.transpose(1, 2).contiguous().view(tl, h_q * d_h).cpu().numpy())
        c_cat = np.concatenate(ctx_l, axis=0)
        y_a = (h_readout_shared_use - xu) if (is_last and layout.readout_mode == "shared_tied") else (h_cons[depth_idx + 1] - xu)
        wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
        wo_u, _ = fit_ridge_auto(c_cat[fit_mask], y_a[fit_mask], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed)
        wo[:rank, :] = wo_u.T
        with torch.no_grad():
            blk.wo.weight.copy_(torch.from_numpy(wo))

        x_pa = [xs + (cs @ wo.T) for xs, cs in zip(x_seq, ctx_l, strict=True)]
        xpa_cat = np.concatenate(x_pa, axis=0)
        y_m = (h_readout_shared_use - xpa_cat[:, :rank]) if (is_last and layout.readout_mode == "shared_tied") else (h_cons[depth_idx + 1] - xpa_cat[:, :rank])
        res_c = (rank + 1) if (is_last and layout.readout_mode == "dual_tied") else (1 if is_last else 0)
        ex_t = h_cons[depth_idx + 1] if (is_last and layout.readout_mode == "dual_tied") else None
        ex_sl = slice(rank, 2 * rank) if (is_last and layout.readout_mode == "dual_tied") else None
        g, u, d, mi = compile_swiglu_matrix(
            x_in_cat=xpa_cat,
            y_target=y_m,
            fit_mask=fit_mask,
            d_model=d_m,
            d_ff=cfg.d_ff,
            layout=layout,
            rmsnorm_eps=cfg.rmsnorm_eps,
            use_kmeans=zcfg.use_kmeans_prototypes,
            use_bilinear=zcfg.use_bilinear_channels,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            reserve_rows=res_c,
            extra_target=ex_t,
            extra_out_slice=ex_sl,
            seed=zcfg.seed + 29 * depth_idx,
        )
        if is_last:
            _apply_last_layer_cancel_rows(g, u, d, int(mi["cur_end"]), xpa_cat=xpa_cat, fit_mask=fit_mask, layout=layout, c_bias_target=float(emb_meta["c_bias_target"]), rmsnorm_eps=cfg.rmsnorm_eps)
        with torch.no_grad():
            blk.w_gate.weight.copy_(torch.from_numpy(g))
            blk.w_up.weight.copy_(torch.from_numpy(u))
            blk.w_down.weight.copy_(torch.from_numpy(d))

        x_out = []
        with torch.no_grad():
            for xs in x_seq:
                tl = xs.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                ot = model._run_dense_block(blk, torch.from_numpy(xs[None]).to(device), cos_t, sin_t, cache=None, bank_idx=0, start_pos=0)
                x_out.append(ot[0].cpu().numpy())
        xo = np.concatenate(x_out, axis=0)
        ev = xo[:, rank : 2 * rank] if (is_last and layout.readout_mode == "dual_tied") else xo[:, :rank]
        tg = h_readout_shared_use if (is_last and layout.readout_mode == "shared_tied") else h_cons[depth_idx + 1]
        vc = float(np.sum(ev[val_mask] * tg[val_mask]) / (np.linalg.norm(ev[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
        layer_metrics.append({"depth": depth_idx, "val_cos": round(vc, 4)})
        return x_out

    # 1. Prelude block(s)
    depth_cur = 0
    for blk in model.prelude_blocks:
        x_clean = _compile_dense_blk(blk, depth_cur, x_clean, is_last=False)
        depth_cur += 1

    e_anchor_seq = [xs.copy() for xs in x_clean]
    e_anchor_cat = np.concatenate(e_anchor_seq, axis=0)

    # 2. Shared Micro-MoE Core blocks (pooled across `n_passes` loops, or zeroed if `zero_core=True`)
    if zero_core:
        with torch.no_grad():
            for blk in model.core_blocks:
                blk.wo.weight.zero_()
                if blk.uses_moe:
                    blk.moe.shared_w_down.weight.zero_()
                    blk.moe.w_down.zero_()
                else:
                    blk.w_down.weight.zero_()
    else:
        # Pool state transitions across all `p = 0..n_passes-1` loops for each core block `c_idx`!
        offs = np.concatenate([[0], np.cumsum([len(x) for x in t_ids_list])])
        for c_idx, blk in enumerate(model.core_blocks):
            x_in_loops = []
            y_tgt_loops = []
            e_loops = []
            for p_idx in range(n_passes):
                d_step = depth_cur + p_idx * cfg.n_core_blocks + c_idx
                # At loop p_idx, state starts from exact prelude output (p_idx=0, c_idx=0) or donor target proxy
                if p_idx == 0 and c_idx == 0:
                    x_p = e_anchor_cat.copy()
                else:
                    x_p = e_anchor_cat.copy()
                    x_p[:, :rank] = h_cons[d_step]
                # Apply exact ConvexAnchorGate when c_idx == 0 (anchor gate runs at start of each loop!)
                if c_idx == 0 and model.anchor_gate is not None:
                    with torch.no_grad():
                        xp_t = torch.from_numpy(x_p[None]).to(device)
                        ea_t = torch.from_numpy(e_anchor_cat[None]).to(device)
                        xp_anc, _ = model.anchor_gate(xp_t, ea_t)
                        x_p = xp_anc[0].cpu().numpy()
                x_in_loops.append(x_p)
                y_tgt_loops.append(h_cons[d_step + 1])
                e_loops.append(e_anchor_cat)

            x_pool = np.concatenate(x_in_loops, axis=0)
            y_pool = np.concatenate(y_tgt_loops, axis=0)
            e_pool = np.concatenate(e_loops, axis=0)
            fit_pool = np.tile(fit_mask, n_passes)

            wq, wk, wv, _, _ = compile_attention_qkv(
                layer_idx=depth_cur + c_idx,
                d_model=d_m,
                n_q_heads=h_q,
                n_kv_heads=h_kv,
                head_dim=d_h,
                rope_base=cfg.rope_base,
                rope_type="full",
                rotary_dim=None,
                layout=layout,
                x_in_cat=x_in_loops[0],
                h0_cat=h0_cat,
                t_ids_list=t_ids_list,
                fit_mask=fit_mask,
                val_idx=val_idx,
                rmsnorm_eps=cfg.rmsnorm_eps,
                attn_strength=zcfg.attn_strength,
                induction_strength=zcfg.induction_strength,
                use_true_prev_induction=zcfg.use_true_prev_induction,
            )
            with torch.no_grad():
                blk.attn_norm.weight.fill_(1.0)
                blk.mlp_norm.weight.fill_(1.0)
                blk.wq.weight.copy_(torch.from_numpy(wq))
                blk.wk.weight.copy_(torch.from_numpy(wk))
                blk.wv.weight.copy_(torch.from_numpy(wv))

            # Run exact attention across all pooled loop passes
            ctx_all = []
            with torch.no_grad():
                for p_idx in range(n_passes):
                    xp_full = x_in_loops[p_idx]
                    for seq_i in range(len(t_ids_list)):
                        xs = xp_full[int(offs[seq_i]) : int(offs[seq_i + 1])]
                        tl = xs.shape[0]
                        cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                        z_a = blk.attn_norm(torch.from_numpy(xs[None]).to(device), backend="torch")
                        q, k, v = blk.project_qkv(z_a, cos_t, sin_t, "torch")
                        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                        ctx_all.append(ao.transpose(1, 2).contiguous().view(tl, h_q * d_h).cpu().numpy())
            c_pool = np.concatenate(ctx_all, axis=0)
            y_a_pool = y_pool - x_pool[:, :rank]
            wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
            wo_u, _ = fit_ridge_auto(c_pool[fit_pool], y_a_pool[fit_pool], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed)
            wo[:rank, :] = wo_u.T
            with torch.no_grad():
                blk.wo.weight.copy_(torch.from_numpy(wo))

            xpa_pool = x_pool + (c_pool @ wo.T)
            y_m_pool = y_pool - xpa_pool[:, :rank]

            if blk.uses_moe:
                moe_res = compile_moe_bank(
                    x_in_cat=xpa_pool,
                    delta_in_cat=(xpa_pool - e_pool),
                    y_target=y_m_pool,
                    fit_mask=fit_pool,
                    d_model=d_m,
                    n_experts=cfg.n_routed_experts,
                    d_expert=cfg.d_expert,
                    top_k=cfg.top_k,
                    layout=layout,
                    has_shared_expert=(cfg.n_shared_experts > 0),
                    rmsnorm_eps=cfg.rmsnorm_eps,
                    auto_ridge=zcfg.auto_ridge,
                    fixed_ridge=zcfg.ridge_mlp_fixed,
                    seed=zcfg.seed + 300 * c_idx,
                )
                with torch.no_grad():
                    blk.moe.router.weight.copy_(torch.from_numpy(moe_res["router_weight"]))
                    blk.moe.load_balance_bias.zero_()
                    if cfg.n_shared_experts > 0:
                        blk.moe.shared_w_gate.weight.copy_(torch.from_numpy(moe_res["shared_w_gate"]))
                        blk.moe.shared_w_up.weight.copy_(torch.from_numpy(moe_res["shared_w_up"]))
                        blk.moe.shared_w_down.weight.copy_(torch.from_numpy(moe_res["shared_w_down"]))
                    blk.moe.w_gate.copy_(torch.from_numpy(moe_res["w_gate"]))
                    blk.moe.w_up.copy_(torch.from_numpy(moe_res["w_up"]))
                    blk.moe.w_down.copy_(torch.from_numpy(moe_res["w_down"]))
            else:
                g, u, d, _ = compile_swiglu_matrix(
                    x_in_cat=xpa_pool,
                    y_target=y_m_pool,
                    fit_mask=fit_pool,
                    d_model=d_m,
                    d_ff=blk.w_gate.out_features,
                    layout=layout,
                    rmsnorm_eps=cfg.rmsnorm_eps,
                    use_kmeans=zcfg.use_kmeans_prototypes,
                    use_bilinear=zcfg.use_bilinear_channels,
                    auto_ridge=zcfg.auto_ridge,
                    fixed_ridge=zcfg.ridge_mlp_fixed,
                    seed=zcfg.seed + 300 * c_idx,
                )
                with torch.no_grad():
                    blk.w_gate.weight.copy_(torch.from_numpy(g))
                    blk.w_up.weight.copy_(torch.from_numpy(u))
                    blk.w_down.weight.copy_(torch.from_numpy(d))

    # Propagate exact `n_passes` loops through the compiled Shrew core so Coda sees exact post-loop states!
    x_loop = [xs.copy() for xs in e_anchor_seq]
    for p_idx in range(n_passes):
        x_next = []
        with torch.no_grad():
            for xs, es in zip(x_loop, e_anchor_seq, strict=True):
                tl = xs.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                xt = torch.from_numpy(xs[None]).to(device)
                et = torch.from_numpy(es[None]).to(device)
                if model.anchor_gate is not None:
                    xt, _ = model.anchor_gate(xt, et)
                for blk in model.core_blocks:
                    xt, _, _ = model._run_core_block(
                        blk, xt, et, cos_t, sin_t, cache=None, bank_idx=0, start_pos=0, end_pos=tl
                    )
                x_next.append(xt[0].cpu().numpy())
        x_loop = x_next
        xo = np.concatenate(x_loop, axis=0)[:, :rank]
        tg = h_cons[depth_cur + (p_idx + 1) * cfg.n_core_blocks]
        vc = float(np.sum(xo[val_mask] * tg[val_mask]) / (np.linalg.norm(xo[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
        layer_metrics.append({"pass": p_idx + 1, "val_cos": round(vc, 4)})

    depth_cur += n_passes * cfg.n_core_blocks

    # 3. Coda block(s)
    x_clean = x_loop
    for c_i, blk in enumerate(model.coda_blocks):
        x_clean = _compile_dense_blk(blk, depth_cur + c_i, x_clean, is_last=(c_i == len(model.coda_blocks) - 1))

    with torch.no_grad():
        model.tok_emb.weight.copy_(torch.from_numpy(tok_emb))
    x_fin_fit = np.concatenate(x_clean, axis=0)[fit_mask]
    _install_final_norm_initial(model, layout, x_fin_fit, emb_meta, rmsnorm_eps=cfg.rmsnorm_eps)
    cal_info = calibrate_final_norm_2d(
        model, layout, t_ids_list, val_idx, device, forward_kwargs={"n_passes": n_passes}
    )

    return model, layout, {
        "target_passes": n_passes,
        "zero_core": zero_core,
        "layers": layer_metrics,
        "calibration": cal_info,
        "layout": layout.to_dict(),
    }
