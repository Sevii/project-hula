"""Pure FP32-math PyTorch ground-truth reference oracles for Sidewinder-36M (`sidewinder36`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sidewinder_rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact FP32-math RMSNorm."""
    orig_dtype = x.dtype
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        wf = weight.float()
        r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = xf * r * wf
    return out.to(orig_dtype)


def sidewinder_swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact FP32-math SwiGLU `silu(gate) * up`."""
    orig_dtype = gate.dtype
    with torch.autocast(device_type=gate.device.type, enabled=False):
        out = F.silu(gate.float()) * up.float()
    return out.to(orig_dtype)


def sidewinder_swiglu_interleaved_ref(gu: torch.Tensor) -> torch.Tensor:
    """Exact FP32-math split-last-dim SwiGLU on `[..., 2*H]` -> `[..., H]`."""
    g, u = gu.chunk(2, dim=-1)
    return sidewinder_swiglu_ref(g, u)


def sidewinder_qk_norm_rope_ref(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-math transpose + PerHeadRMSNorm + PartialRoPE on `q_proj [B,T,Hq,Dh]`, `k_proj [B,T,Hkv,Dh]`."""
    orig_dtype = q_proj.dtype
    rot_half = rotary_dim // 2
    with torch.autocast(device_type=q_proj.device.type, enabled=False):
        c = cos[..., :rot_half].float()
        s = sin[..., :rot_half].float()

        def _proc(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.transpose(1, 2).float()  # [B, H, T, Dh]
            r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
            xn = xf * r * w.float()
            if rotary_dim == 0:
                return xn.to(orig_dtype)
            x_rot = xn[..., :rotary_dim]
            x1 = x_rot[..., 0::2]
            x2 = x_rot[..., 1::2]
            y1 = x1 * c - x2 * s
            y2 = x1 * s + x2 * c
            y_rot = torch.stack((y1, y2), dim=-1).flatten(-2)
            if rotary_dim == xn.shape[-1]:
                return y_rot.to(orig_dtype)
            return torch.cat((y_rot, xn[..., rotary_dim:]), dim=-1).to(orig_dtype)

        return _proc(q_proj, q_norm_w), _proc(k_proj, k_norm_w)


def sidewinder_stage_rms_pair_cat_ref(
    h: torch.Tensor,
    stage_vec: torch.Tensor,
    anchor: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-math `h_s = h + stage_vec` and `gate_in = cat(RMS_free(h_s), RMS_free(anchor))`."""
    orig_dtype = h.dtype
    with torch.autocast(device_type=h.device.type, enabled=False):
        hs_f = h.float() + stage_vec.float()
        hs = hs_f.to(orig_dtype)
        # Compute RMS on hs (in orig_dtype -> float) matching eager `h_in + tag_in` then `parameter_free_rms`
        hs_q = hs.float()
        af = anchor.float()
        uh = (hs_q * torch.rsqrt(hs_q.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(orig_dtype)
        ua = (af * torch.rsqrt(af.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(orig_dtype)
        gate_in = torch.cat((uh, ua), dim=-1)
    return hs, gate_in


def sidewinder_sigmoid_blend_ref(
    raw_gate: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor
) -> torch.Tensor:
    """Exact FP32-math `gamma = sigmoid(raw_gate); out = (1 - gamma) * h + gamma * anchor`."""
    orig_dtype = h.dtype
    with torch.autocast(device_type=h.device.type, enabled=False):
        g = torch.sigmoid(raw_gate.float())
        out = (1.0 - g) * h.float() + g * anchor.float()
    return out.to(orig_dtype)


def sidewinder_mlp_norm_delta_cat_ref(
    h: torch.Tensor,
    anchor: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-math `z_m = RMSNorm(h, norm_w)` and `router_in = cat(z_m, RMS_free(h - anchor))`."""
    orig_dtype = h.dtype
    with torch.autocast(device_type=h.device.type, enabled=False):
        hf = h.float()
        af = anchor.float()
        wf = norm_w.float()
        zm = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * wf).to(orig_dtype)
        df = (h - anchor).float()
        delta = (df * torch.rsqrt(df.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(orig_dtype)
        router_in = torch.cat((zm, delta), dim=-1)
    return zm, router_in


def sidewinder_moe_permute_ref(
    z_flat: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group tokens by top-k expert assignments returning `(sorted_z, offs, sorted_tok, tok_to_sorted)`."""
    n_tok, k = idx.shape
    flat_idx = idx.reshape(-1)
    order = torch.argsort(flat_idx, stable=True)
    sorted_exp = flat_idx[order]
    sorted_tok = torch.div(order, k, rounding_mode="floor").to(torch.int32)
    sorted_z = z_flat.index_select(0, sorted_tok.long()).contiguous()
    counts = torch.bincount(sorted_exp, minlength=n_experts)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    tok_to_sorted = torch.empty((n_tok * k,), dtype=torch.int32, device=z_flat.device)
    tok_to_sorted[order] = torch.arange(n_tok * k, dtype=torch.int32, device=z_flat.device)
    return sorted_z, offs, sorted_tok, tok_to_sorted.view(n_tok, k)


def sidewinder_moe_unpermute_add_ref(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    sorted_tok: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32-math `h_resid + y_shared + sum_k weights[n, k] * sorted_out[tok_to_sorted[n, k]]`."""
    del sorted_tok
    orig_dtype = h_resid.dtype
    with torch.autocast(device_type=h_resid.device.type, enabled=False):
        p0 = tok_to_sorted[:, 0].long()
        p1 = tok_to_sorted[:, 1].long()
        w0 = weights[:, 0:1].float()
        w1 = weights[:, 1:2].float()
        routed = (sorted_out[p0].float() * w0 + sorted_out[p1].float() * w1).to(orig_dtype)
        out = (h_resid.float() + y_shared.float() + routed.float()).to(orig_dtype)
    return out


def sidewinder_dual_ce_kl_loss_ref(
    z1: torch.Tensor,
    z4_det: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    weight_denom: float,
    w_stage1: float,
    w_kl: float,
    kl_temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32-math Stage-1 CE + detached forward-KL distillation loss and metrics."""
    device = z1.device
    with torch.autocast(device_type=device.type, enabled=False):
        w = token_weights.float().reshape(-1)
        mask = w > 0
        norm_w = torch.tensor(float(weight_denom), dtype=torch.float32, device=device).clamp_min(1e-6)
        if not bool(mask.any().item()):
            zero = z1.float().sum() * 0.0
            return zero, zero.detach(), zero.detach(), torch.tensor(1.0, dtype=torch.float32, device=device)
        flat_w = w[mask]
        flat_z1 = z1.float().reshape(-1, z1.shape[-1])[mask]
        flat_z4 = z4_det.detach().float().reshape(-1, z4_det.shape[-1])[mask]
        flat_y = targets.reshape(-1)[mask].long()

        ce1_per = F.cross_entropy(flat_z1, flat_y, reduction="none")
        ce1 = (ce1_per * flat_w).sum() / norm_w

        temp = float(kl_temp)
        log_p1 = F.log_softmax(flat_z1 / temp, dim=-1)
        p4 = F.softmax(flat_z4 / temp, dim=-1)
        log_p4 = F.log_softmax(flat_z4 / temp, dim=-1)
        kl_per = (p4 * (log_p4 - log_p1)).sum(dim=-1)
        kl = (kl_per * flat_w).sum() / norm_w

        loss = float(w_stage1) * ce1 + float(w_kl) * (temp * temp) * kl
        with torch.no_grad():
            agree = (flat_z1.argmax(dim=-1) == flat_z4.argmax(dim=-1)).float().mean()
    return loss, ce1.detach(), kl.detach(), agree


def sidewinder_wavefront_sync_anchor_decode_ref(
    h_pack: torch.Tensor,
    anchor_pack: torch.Tensor,
    e_stage: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    stages: list[int],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32-math decode `SyncAnchor(h_pack + e_stage[stages], anchor_pack)` for `M <= 4`."""
    orig_dtype = h_pack.dtype
    with torch.autocast(device_type=h_pack.device.type, enabled=False):
        s_idx = torch.tensor(stages, dtype=torch.long, device=h_pack.device)
        x_in = h_pack.float() + e_stage[s_idx].float()
        uh = x_in * torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        ua = anchor_pack.float() * torch.rsqrt(anchor_pack.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
        gate_in = torch.cat((uh, ua), dim=-1)
        mid = F.silu(F.linear(gate_in, w_down.float()))
        gamma = torch.sigmoid(F.linear(mid, w_up.float(), b_up.float()))
        out = (1.0 - gamma) * x_in + gamma * anchor_pack.float()
    return out.to(orig_dtype)


def sidewinder_wavefront_attn_decode_ref(
    h_pack: torch.Tensor,
    attn_norm_w: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    k_banks: torch.Tensor,
    v_banks: torch.Tensor,
    bank_indices: list[int],
    positions: list[int],
    n_q_heads: int = 8,
    n_kv_heads: int = 4,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32-math fused decode Attention + Multi-Bank KV write + GQA + Wo + residual add for `M <= 4`."""
    orig_dtype = h_pack.dtype
    m, d = h_pack.shape
    hd = d // n_q_heads
    n_rep = n_q_heads // n_kv_heads
    rot_half = rotary_dim // 2
    with torch.autocast(device_type=h_pack.device.type, enabled=False):
        hf = h_pack.float()
        z = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * attn_norm_w.float()
        q = F.linear(z, wq.float()).view(m, n_q_heads, hd)
        k = F.linear(z, wk.float()).view(m, n_kv_heads, hd)
        v = F.linear(z, wv.float()).view(m, n_kv_heads, hd)

        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * q_norm_w.float()
        k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * k_norm_w.float()

        pos_t = torch.tensor(positions, dtype=torch.long, device=h_pack.device)
        cos = rope_cos[0, 0, pos_t, :rot_half].float().unsqueeze(1)  # [M, 1, rot_half]
        sin = rope_sin[0, 0, pos_t, :rot_half].float().unsqueeze(1)

        def _rope(x: torch.Tensor) -> torch.Tensor:
            if rotary_dim == 0:
                return x
            xr = x[..., :rotary_dim]
            x1, x2 = xr[..., 0::2], xr[..., 1::2]
            yr = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
            return yr if rotary_dim == hd else torch.cat((yr, x[..., rotary_dim:]), dim=-1)

        q = _rope(q)
        k = _rope(k)

        rows: list[torch.Tensor] = []
        scale = hd ** -0.5
        for r in range(m):
            bi = int(bank_indices[r])
            pos = int(positions[r])
            k_banks[bi, 0, :, pos, :].copy_(k[r].to(k_banks.dtype))
            v_banks[bi, 0, :, pos, :].copy_(v[r].to(v_banks.dtype))
            kf = k_banks[bi, 0, :, : pos + 1, :].float()  # [H_kv, L, Dh]
            vf = v_banks[bi, 0, :, : pos + 1, :].float()
            if n_rep > 1:
                kf = kf.repeat_interleave(n_rep, dim=0)
                vf = vf.repeat_interleave(n_rep, dim=0)
            scores = torch.einsum("hd,hld->hl", q[r], kf) * scale
            probs = F.softmax(scores, dim=-1)
            ctx = torch.einsum("hl,hld->hd", probs, vf).reshape(d)
            rows.append(ctx)
        attn_pack = torch.stack(rows, dim=0)
        out = hf + F.linear(attn_pack, wo.float())
    return out.to(orig_dtype)


def sidewinder_wavefront_moe_decode_ref(
    h_pack: torch.Tensor,
    anchor_pack: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    router_w: torch.Tensor,
    load_balance_bias: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-math fused decode `mlp_norm + delta_rms + route + top2 + 1 shared + 2 routed + resid` (`M <= 4`)."""
    orig_dtype = h_pack.dtype
    m, d = h_pack.shape
    with torch.autocast(device_type=h_pack.device.type, enabled=False):
        hf = h_pack.float()
        af = anchor_pack.float()
        zm = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * mlp_norm_w.float()
        diff = hf - af
        delta = diff * torch.rsqrt(diff.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        feat = torch.cat((zm, delta), dim=-1)
        logits = F.linear(feat, router_w.float())
        idx = torch.topk(logits + load_balance_bias.float(), k=2, dim=-1).indices
        weights = F.softmax(logits.gather(-1, idx), dim=-1)

        y_sh = F.linear(F.silu(F.linear(zm, sh_gate.float())) * F.linear(zm, sh_up.float()), sh_down.float())
        y_rt = torch.zeros_like(y_sh)
        for r in range(m):
            for s in range(2):
                e = int(idx[r, s].item())
                g = F.linear(zm[r], r_gate[e].float())
                u = F.linear(zm[r], r_up[e].float())
                y_rt[r] += weights[r, s] * F.linear(F.silu(g) * u, r_down[e].float())
        out = hf + y_sh + y_rt
    return out.to(orig_dtype), idx


def sidewinder_lm_head_argmax_decode_ref(h_pack: torch.Tensor, tok_emb_w: torch.Tensor) -> torch.Tensor:
    """Exact FP32-math fused LM-head argmax returning `[M]` int64 token IDs."""
    with torch.autocast(device_type=h_pack.device.type, enabled=False):
        logits = F.linear(h_pack.float(), tok_emb_w.float())
        return logits.argmax(dim=-1)


def sidewinder_dense_swiglu_decode_ref(
    h_pack: torch.Tensor,
    in_norm_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    final_norm_w: torch.Tensor | None = None,
    draft_w1: torch.Tensor | None = None,
    draft_w2: torch.Tensor | None = None,
    draft_row_idx: int = -1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32-math decode dense SwiGLU block (Prelude F=1024 or Coda F=1280 + optional DraftAdapter + final_norm)."""
    orig_dtype = h_pack.dtype
    with torch.autocast(device_type=h_pack.device.type, enabled=False):
        hf = h_pack.float().clone()
        if draft_row_idx >= 0 and draft_w1 is not None and draft_w2 is not None:
            hr = hf[draft_row_idx : draft_row_idx + 1]
            ur = hr * torch.rsqrt(hr.pow(2).mean(dim=-1, keepdim=True) + float(eps))
            hf[draft_row_idx : draft_row_idx + 1] = hr + F.linear(F.silu(F.linear(ur, draft_w1.float())), draft_w2.float())
        z = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * in_norm_w.float()
        out = hf + F.linear(F.silu(F.linear(z, w_gate.float())) * F.linear(z, w_up.float()), w_down.float())
        if final_norm_w is not None:
            out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * final_norm_w.float()
    return out.to(orig_dtype)
