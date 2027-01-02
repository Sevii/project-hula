"""Step-0 ('from zero') compilers for Gemma-48M (`47,980,548` params, `d=1536`, `d_ff=6144`, `8Q/1KV`).

Supports TWO direct head-to-head modes at Step 0:
  1. `build_gemma48_raw_copy`: Hash-verified raw Gemma-4-E2B Layer-0 weight + 6,702 matched embedding copy (`F`),
     plus optional fit-only `readout_log_scale` calibration so its Step-0 BPB is measured fairly!
  2. `compile_gemma48_zero_shot`: Full-width (`d = 1,536`, `rank` up to `512`–`766`!) spectral compilation
     into Gemma-48M's shared 4-pass native block (`G-full`), respecting:
       - `x0 = sqrt(d_model) * E[ids]` input scaling (`~39.19 * E`)
       - Gemma-4 half-split RoPE (`head_dim = 256`, `8Q / 1KV -> kv_dim = 256`)
       - Q/K gained RMSNorm + gain-free V RMSNorm!
       - Pre- & Post-Attention and Pre- & Post-FFN gained RMSNorms!
       - Gated GELU (tanh) FFN (`d_ff = 6,144`)!
       - Pass interpolation gates `xr = x(r-1) + sigmoid(a_r) * (B(x(r-1)) - x(r-1))`
       - Soft-capped readout `30 * tanh(exp(b) * (N_final(x_P) @ E^T) / 30)`
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.gemma48.config import GEMMA48_EXACT_PARAMS, Gemma48ModelConfig
from models.gemma48.donor import DEFAULT_DONOR_CACHE, build_gemma48_arm
from models.gemma48.model import Gemma48Transformer, apply_gemma_rope, build_gemma_rope_cache, build_sliding_window_dense_mask
from shared.spectral_graft.stage0_loop30 import Stage0Layout, golden_section_min, rms_np
from shared.spectral_graft.zero_shot.adapters.dense_seq import (
    _apply_last_layer_cancel_rows,
    _install_final_norm_initial,
    build_tied_embedding_matrix,
    calibrate_final_norm_2d,
)
from shared.spectral_graft.zero_shot.core import (
    ZeroShotConfig,
    compile_attention_qkv,
    compile_swiglu_matrix,
    fit_ridge_auto,
    make_zero_shot_layout,
)


@torch.no_grad()
def build_gemma48_raw_copy(
    cfg: Gemma48ModelConfig,
    *,
    arm: str = "F",
    donor_cache: Path = DEFAULT_DONOR_CACHE,
    t_ids_list: Sequence[Sequence[int]] | None = None,
    val_idx: set[int] | None = None,
    calibrate_scale: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Gemma48Transformer, dict[str, Any]]:
    """Build hash-verified Gemma-48M raw Layer-0 copy (`F`, `E`, or `S`), with optional fit-only readout scale tuning."""
    model, audit = build_gemma48_arm(arm, cfg=cfg, cache_dir=donor_cache)  # type: ignore[arg-type]
    model = model.to(device).float()
    assert model.count_parameters() == GEMMA48_EXACT_PARAMS

    cal_info: dict[str, Any] = {}
    if calibrate_scale and t_ids_list is not None and val_idx is not None:
        # Tune ONLY the 1 scalar `readout_log_scale` strictly on fit anchors so raw F isn't penalized by default scale 0.25.
        model.eval()
        h_list, y_list = [], []
        tot = 0
        for i, ids in enumerate(t_ids_list):
            if i in val_idx or len(ids) < 2:
                continue
            t_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            h_out, _ = model.forward_hidden(t_in, intra_doc_mask=False, use_flex_mask=False)
            h_list.append(h_out[0].float())
            y_list.append(torch.tensor(ids[1:], dtype=torch.long, device=device))
            tot += len(ids) - 1
            if tot >= 2048:
                break
        if h_list:
            h_cat = torch.cat(h_list, dim=0)
            y_cat = torch.cat(y_list, dim=0)
            raw_lg = F.linear(h_cat, model.tok_emb.weight.float())
            cap = float(cfg.logit_softcap)

            def _ce(log_s: float) -> float:
                s = math.exp(log_s)
                return float(F.cross_entropy(cap * torch.tanh(s * raw_lg / cap), y_cat).item())

            best_ls = golden_section_min(_ce, lo=-3.0, hi=4.0, iters=32)
            model.logit_log_scale.fill_(best_ls)
            cal_info = {"calibrated_readout_scale": round(math.exp(best_ls), 4), "fit_ce": round(_ce(best_ls), 4)}
    return model, {"audit_arm": arm, "calibration": cal_info}


@torch.no_grad()
def compile_gemma48_zero_shot(
    cfg: Gemma48ModelConfig,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device = torch.device("cpu"),
    *,
    target_passes: int = 4,
) -> Tuple[Gemma48Transformer, Stage0Layout, dict[str, Any]]:
    """Compile a full-width (`d = 1,536`, `d_ff = 6,144`) spectral graft into Gemma-48M's shared 4-pass block.

    Because `x0 = sqrt(1536) * E[ids]`, we store `tok_emb = tok_emb_raw / sqrt(d_model)` so `x0`
    enters Pass 1 with exact `rms = 1.0` spine + `b0` ballast rail, while `readout_log_scale` absorbs
    the exact `sqrt(d_model)` factor cleanly at readout (`N_final(x_P) @ E^T`)!
    """
    n_passes = max(1, min(int(target_passes), int(cfg.n_passes)))
    # Resample consensus onto `n_passes + 1` depths (0 -> 1 -> ... -> n_passes)
    h_orig = cons["H_cons"]
    n_src = len(h_orig) - 1
    h_grid = []
    for s in range(n_passes + 1):
        f = s * n_src / float(n_passes)
        l0 = int(math.floor(f))
        l1 = min(n_src, l0 + 1)
        a = f - l0
        h_grid.append(
            h_orig[l1 if s == n_passes else l0]
            if (s == n_passes or l0 == l1)
            else ((1.0 - a) * h_orig[l0] + a * h_orig[l1]).astype(np.float32)
        )
    cons_use = dict(cons)
    cons_use["H_cons"] = h_grid

    d_m = int(cfg.d_model)  # 1536
    d_ff = int(cfg.d_ff)    # 6144
    h_q = int(cfg.n_q_heads)   # 8
    h_kv = int(cfg.n_kv_heads) # 1
    d_h = int(cfg.head_dim)    # 256
    layout = make_zero_shot_layout(d_m, zcfg.rank, zcfg.readout_mode, b0=zcfg.b0)
    rank = layout.rank

    torch.manual_seed(zcfg.seed)
    model = Gemma48Transformer(cfg).to(device).float()
    if cfg.vocab_size == 8192 and cfg.d_model == 1536 and cfg.d_ff == 6144:
        assert model.count_parameters() == GEMMA48_EXACT_PARAMS

    # Fresh block scalar = 1.0 (not Gemma layer-0's 0.01855!), clean unit norms inside block.
    blk = model.block
    blk.layer_scalar.fill_(1.0)
    blk.input_layernorm.weight.fill_(1.0)
    blk.post_attention_layernorm.weight.fill_(1.0)
    blk.pre_feedforward_layernorm.weight.fill_(1.0)
    blk.post_feedforward_layernorm.weight.fill_(1.0)
    # Set repeat gates so passes 2..n_passes apply full step (sigmoid(+3.0) ≈ 0.9526) or 0 for 1-pass!
    if model.repeat_gate_logits.numel() > 0:
        model.repeat_gate_logits.fill_(-12.0 if n_passes == 1 else 3.0)

    rng = np.random.default_rng(zcfg.seed + 88)
    emb_meta = build_tied_embedding_matrix(
        vocab_size=int(cfg.vocab_size),
        d_model=d_m,
        layout=layout,
        cons=cons_use,
        zcfg=zcfg,
        n_layers=n_passes,
        rmsnorm_eps=float(cfg.rmsnorm_eps),
        rng=rng,
    )
    tok_emb_x0 = emb_meta["tok_emb"]  # This is what we want x0 = sqrt(d_model) * E to equal!
    h_cons = emb_meta["h_cons"]
    h_readout_shared_use = emb_meta["h_readout_shared_use"]
    embed_scale = math.sqrt(float(d_m))

    # Store E = tok_emb_x0 / sqrt(d_model) so x0 == tok_emb_x0 EXACTLY!
    model.tok_emb.weight.copy_(torch.from_numpy((tok_emb_x0 / embed_scale).astype(np.float32)).to(device))
    # Absorb embed_scale into logit_log_scale so exp(b) * (h @ E^T) == h @ tok_emb_x0^T!
    model.logit_log_scale.fill_(math.log(embed_scale))

    fit_mask = cons_use["fit_mask"]
    val_mask = cons_use["val_mask"]
    val_idx = cons_use["val_idx"]
    x0_seq = [tok_emb_x0[np.array(ids, dtype=np.int64)].copy() for ids in t_ids_list]
    x0_cat = np.concatenate(x0_seq, axis=0)
    h0_cat = x0_cat[:, :rank].copy()

    # Pool transitions across all `p = 0..n_passes-1` for the single shared Gemma-48M block!
    # Pass 0 applies `B(x0)` directly; Pass r >= 1 applies `x + g * (B(x) - x)` -> delta = g * (attn + ffn).
    gate_val = float(torch.sigmoid(model.repeat_gate_logits[0]).item()) if (n_passes > 1 and model.repeat_gate_logits.numel() > 0) else 1.0
    x_in_passes = []
    y_tgt_passes = []
    for p_idx in range(n_passes):
        if p_idx == 0:
            xp = x0_cat.copy()
        else:
            xp = x0_cat.copy()
            xp[:, :rank] = h_cons[p_idx]
        x_in_passes.append(xp)
        if p_idx == n_passes - 1 and layout.readout_mode == "shared_tied":
            y_tgt_passes.append(h_readout_shared_use)
        else:
            y_tgt_passes.append(h_cons[p_idx + 1])

    x_pool = np.concatenate(x_in_passes, axis=0)
    y_pool = np.concatenate(y_tgt_passes, axis=0)
    fit_pool = np.tile(fit_mask, n_passes)

    # 1. Compile Gemma-4 Half-Split RoPE Attention (`8Q / 1KV`, `head_dim = 256`, `kv_dim = 256`)!
    # NOTE: Gemma4Attention applies gained q_norm/k_norm AND gain-free v_norm (`RMSNorm(v)` without gain)!
    wq, wk, wv, qnw, knw = compile_attention_qkv(
        layer_idx=0 if n_passes == 1 else 1,
        d_model=d_m,
        n_q_heads=h_q,
        n_kv_heads=h_kv,
        head_dim=d_h,
        rope_base=float(cfg.rope_base),
        rope_type="gemma_half",
        rotary_dim=None,
        layout=layout,
        x_in_cat=x0_cat,
        h0_cat=h0_cat,
        t_ids_list=t_ids_list,
        fit_mask=fit_mask,
        val_idx=val_idx,
        rmsnorm_eps=float(cfg.rmsnorm_eps),
        attn_strength=zcfg.attn_strength,
        induction_strength=zcfg.induction_strength,
        use_true_prev_induction=False,  # single shared block has no distinct even/odd layer pair
        has_qk_norm=True,
    )
    attn = blk.self_attn
    attn.q_proj.weight.copy_(torch.from_numpy(wq).to(device))
    attn.k_proj.weight.copy_(torch.from_numpy(wk).to(device))
    attn.v_proj.weight.copy_(torch.from_numpy(wv).to(device))
    assert qnw is not None and knw is not None
    attn.q_norm.weight.copy_(torch.from_numpy(qnw).to(device))
    attn.k_norm.weight.copy_(torch.from_numpy(knw).to(device))

    # Run exact Gemma4 attention (including gain-free v_norm, sliding window, and exact attn_scale!)
    offs = np.concatenate([[0], np.cumsum([len(x) for x in t_ids_list])])
    ctx_all = []
    for p_idx in range(n_passes):
        xp_full = x_in_passes[p_idx]
        for seq_i in range(len(t_ids_list)):
            xs = xp_full[int(offs[seq_i]) : int(offs[seq_i + 1])]
            tl = xs.shape[0]
            cos_t, sin_t = build_gemma_rope_cache(tl, d_h, float(cfg.rope_base), device)
            cos_4 = cos_t[None, None, :, :]
            sin_4 = sin_t[None, None, :, :]
            z = blk.input_layernorm(torch.from_numpy(xs[None]).to(device))
            q = apply_gemma_rope(attn.q_norm(attn.q_proj(z).view(1, tl, h_q, d_h).transpose(1, 2)), cos_4, sin_4)
            k = apply_gemma_rope(attn.k_norm(attn.k_proj(z).view(1, tl, h_kv, d_h).transpose(1, 2)), cos_4, sin_4)
            v = attn.v_norm(attn.v_proj(z).view(1, tl, h_kv, d_h).transpose(1, 2))
            mask = build_sliding_window_dense_mask(tl, int(cfg.sliding_window), device)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=attn.attn_scale, enable_gqa=True)
            ctx_all.append(ao.transpose(1, 2).contiguous().view(tl, h_q * d_h).cpu().numpy())

    c_pool = np.concatenate(ctx_all, axis=0)
    # Note Gemma-4 has post_attention_layernorm around o_proj(ctx)!
    # Because post_attention_layernorm normalizes `o_proj(ctx)` to unit RMS along d_model,
    # its output has RMS = 1.0 on ALL 1536 dims (so norm = sqrt(1536) ≈ 39.2!).
    # Setting post_attention_layernorm.weight = `attn_rms_target` scales the residual cleanly!
    y_a_pool = y_pool - x_pool[:, :rank]
    # Account for pass-r gate scaling
    if n_passes > 1:
        n_tok = len(x0_cat)
        for p_idx in range(1, n_passes):
            y_a_pool[p_idx * n_tok : (p_idx + 1) * n_tok] /= max(1e-4, gate_val)

    wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
    wo_u, lam_a = fit_ridge_auto(c_pool[fit_pool], y_a_pool[fit_pool], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed)
    wo[:rank, :] = wo_u.T
    # Match post_attention_layernorm gain to the actual raw RMS of `c_pool @ wo.T` on fit tokens (bounded sample)!
    fit_idx_p = np.where(fit_pool)[0]
    sub_p = fit_idx_p[:: max(1, len(fit_idx_p) // 4096)][:4096]
    raw_a = c_pool[sub_p] @ wo.T
    rms_a = float(np.mean(np.sqrt(np.mean(raw_a ** 2, axis=1) + float(cfg.rmsnorm_eps))))
    attn.o_proj.weight.copy_(torch.from_numpy(wo).to(device))
    blk.post_attention_layernorm.weight.fill_(rms_a)

    # Exact post-attention state `u = x + post_attn_norm(o_proj(ctx))` (chunked for low peak RAM)
    u_pool = x_pool.copy()
    for st in range(0, len(x_pool), 4096):
        en = min(len(x_pool), st + 4096)
        u_pool[st:en] += rms_np(c_pool[st:en] @ wo.T, float(cfg.rmsnorm_eps)) * rms_a

    # 2. Compile Full `d_ff = 6,144` Gated GELU (tanh) FFN!
    #    For dual_tied readout on a shared block: also write readout slice `[rank : 2*rank)` + bias rail!
    y_m_pool = y_pool - u_pool[:, :rank]
    if n_passes > 1:
        n_tok = len(x0_cat)
        for p_idx in range(1, n_passes):
            y_m_pool[p_idx * n_tok : (p_idx + 1) * n_tok] /= max(1e-4, gate_val)

    is_dual = layout.readout_mode == "dual_tied"
    # On a shared block, target `u_pool[:, rank:2*rank]` directly toward `h_cons[-1]` on the final pass!
    # Even cleaner: solve `extra_target` on ALL passes so `[rank:2*rank)` converges monotonically to `h_cons[-1]`
    # while cancelling initial `x0[:, rank:2*rank)` on pass 1!
    extra_tgt = (y_pool - u_pool[:, rank : 2 * rank]) if is_dual else None
    extra_sl = slice(rank, 2 * rank) if is_dual else None

    g, u_w, d_w, mlp_info = compile_swiglu_matrix(
        x_in_cat=u_pool,
        y_target=y_m_pool,
        fit_mask=fit_pool,
        d_model=d_m,
        d_ff=d_ff,
        layout=layout,
        rmsnorm_eps=float(cfg.rmsnorm_eps),
        use_kmeans=zcfg.use_kmeans_prototypes,
        use_bilinear=zcfg.use_bilinear_channels,
        auto_ridge=zcfg.auto_ridge,
        fixed_ridge=zcfg.ridge_mlp_fixed,
        reserve_rows=1,
        extra_target=extra_tgt,
        extra_out_slice=extra_sl,
        activation="geglu_tanh",
        seed=zcfg.seed + 505,
    )
    # Write constant `c_bias_target` into `d_bias` on row 0 and cancel initial `d_bias` on the reserved row
    cur_end = int(mlp_info["cur_end"])
    rms_u_fit = np.sqrt(np.mean(u_pool[fit_pool] ** 2, axis=1) + float(cfg.rmsnorm_eps))
    rms_u_mean = float(np.mean(rms_u_fit))
    z_rail_u = float(np.mean(layout.b0 / rms_u_fit))
    c_gelu_3 = float(0.5 * 3.0 * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (3.0 + 0.044715 * 27.0))))
    if cur_end < d_ff and z_rail_u > 1e-4:
        g[cur_end, layout.d_star] = 3.0 / z_rail_u
        u_w[cur_end, layout.d_bias] = 1.0 / c_gelu_3
        d_w[layout.d_bias, cur_end] = -rms_u_mean
        d_w[layout.d_bias, 0] = float(emb_meta["c_bias_target"])

    # Match `post_feedforward_layernorm` gain to actual raw FFN output RMS on fit tokens (bounded sample)!
    u_n = rms_np(u_pool[sub_p], float(cfg.rmsnorm_eps))
    g_a = u_n @ g.T
    c_sqrt = math.sqrt(2.0 / math.pi)
    act_f = 0.5 * g_a * (1.0 + np.tanh(c_sqrt * (g_a + 0.044715 * (g_a ** 3)))) * (u_n @ u_w.T)
    raw_f = act_f @ d_w.T
    rms_f = float(np.mean(np.sqrt(np.mean(raw_f ** 2, axis=1) + float(cfg.rmsnorm_eps))))

    blk.mlp.gate_proj.weight.copy_(torch.from_numpy(g).to(device))
    blk.mlp.up_proj.weight.copy_(torch.from_numpy(u_w).to(device))
    blk.mlp.down_proj.weight.copy_(torch.from_numpy(d_w).to(device))
    blk.post_feedforward_layernorm.weight.fill_(rms_f)

    # Propagate exact `n_passes` forward through Gemma-48M to inspect `x_fin_fit` and calibrate `readout_norm`!
    x_fin_l = []
    model.eval()
    for ids in t_ids_list:
        t_in = torch.tensor([ids], dtype=torch.long, device=device)
        # Capture pre-final_norm tensor via hook
        cap = []
        hk = model.final_norm.register_forward_pre_hook(lambda _m, a: cap.append(a[0][0].detach().float().cpu().numpy()))
        try:
            model.forward_hidden(t_in, passes=n_passes, intra_doc_mask=False, use_flex_mask=False)
        finally:
            hk.remove()
        x_fin_l.append(cap[-1])
    x_fin_cat = np.concatenate(x_fin_l, axis=0)
    ev = x_fin_cat[:, rank : 2 * rank] if is_dual else x_fin_cat[:, :rank]
    tg = h_cons[-1] if is_dual else h_readout_shared_use
    vc = float(np.sum(ev[val_mask] * tg[val_mask]) / (np.linalg.norm(ev[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))

    _install_final_norm_initial(model, layout, x_fin_cat[fit_mask], emb_meta, rmsnorm_eps=float(cfg.rmsnorm_eps))
    cal_info = calibrate_final_norm_2d(
        model, layout, t_ids_list, val_idx, device,
        forward_kwargs={"passes": n_passes}, is_gemma48=True,
    )

    return model, layout, {
        "target_passes": n_passes,
        "val_cos": round(vc, 4),
        "rms_attn_gain": round(rms_a, 4),
        "rms_ffn_gain": round(rms_f, 4),
        "ridge_attn": lam_a,
        "mlp_info": mlp_info,
        "calibration": cal_info,
        "layout": layout.to_dict(),
    }
