"""PyTorch baseline implementations for Sidewinder-36M (`sidewinder36`) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.sidewinder36.kernels.reference import (
    sidewinder_dense_swiglu_decode_ref,
    sidewinder_dual_ce_kl_loss_ref,
    sidewinder_lm_head_argmax_decode_ref,
    sidewinder_mlp_norm_delta_cat_ref,
    sidewinder_moe_permute_ref,
    sidewinder_moe_unpermute_add_ref,
    sidewinder_qk_norm_rope_ref,
    sidewinder_rmsnorm_ref,
    sidewinder_sigmoid_blend_ref,
    sidewinder_stage_rms_pair_cat_ref,
    sidewinder_wavefront_attn_decode_ref,
    sidewinder_wavefront_moe_decode_ref,
    sidewinder_wavefront_sync_anchor_decode_ref,
)


def sidewinder_rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype), eps) if hasattr(F, "rms_norm") else sidewinder_rmsnorm_ref(x, weight, eps)


def sidewinder_swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def sidewinder_swiglu_interleaved_torch(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    return (F.silu(g) * u).contiguous()


def sidewinder_qk_norm_rope_torch(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return sidewinder_qk_norm_rope_ref(q_proj, k_proj, q_norm_w, k_norm_w, cos, sin, rotary_dim=rotary_dim, eps=eps)


def sidewinder_stage_rms_pair_cat_torch(
    h: torch.Tensor, stage_vec: torch.Tensor, anchor: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    return sidewinder_stage_rms_pair_cat_ref(h, stage_vec, anchor, eps=eps)


def sidewinder_sigmoid_blend_torch(
    raw_gate: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor
) -> torch.Tensor:
    return sidewinder_sigmoid_blend_ref(raw_gate, h, anchor)


def sidewinder_mlp_norm_delta_cat_torch(
    h: torch.Tensor, anchor: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    return sidewinder_mlp_norm_delta_cat_ref(h, anchor, norm_w, eps=eps)


def sidewinder_moe_permute_torch(
    z_flat: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return sidewinder_moe_permute_ref(z_flat, idx, n_experts)


def sidewinder_moe_unpermute_add_torch(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    sorted_tok: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor,
) -> torch.Tensor:
    return sidewinder_moe_unpermute_add_ref(sorted_out, weights, tok_to_sorted, sorted_tok, h_resid, y_shared)


def sidewinder_dual_ce_kl_loss_torch(
    z1: torch.Tensor,
    z4_det: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    weight_denom: float,
    w_stage1: float,
    w_kl: float,
    kl_temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return sidewinder_dual_ce_kl_loss_ref(z1, z4_det, targets, token_weights, weight_denom, w_stage1, w_kl, kl_temp)


def sidewinder_wavefront_sync_anchor_decode_torch(
    h_pack: torch.Tensor,
    anchor_pack: torch.Tensor,
    e_stage: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    stages: list[int],
    eps: float = 1e-6,
) -> torch.Tensor:
    return sidewinder_wavefront_sync_anchor_decode_ref(
        h_pack, anchor_pack, e_stage, w_down, w_up, b_up, stages, eps=eps
    )


def sidewinder_wavefront_attn_decode_torch(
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
    return sidewinder_wavefront_attn_decode_ref(
        h_pack,
        attn_norm_w,
        wq,
        wk,
        wv,
        wo,
        q_norm_w,
        k_norm_w,
        rope_cos,
        rope_sin,
        k_banks,
        v_banks,
        bank_indices,
        positions,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        rotary_dim=rotary_dim,
        eps=eps,
    )


def sidewinder_wavefront_moe_decode_torch(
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
    return sidewinder_wavefront_moe_decode_ref(
        h_pack,
        anchor_pack,
        mlp_norm_w,
        router_w,
        load_balance_bias,
        sh_gate,
        sh_up,
        sh_down,
        r_gate,
        r_up,
        r_down,
        eps=eps,
    )


def sidewinder_lm_head_argmax_decode_torch(h_pack: torch.Tensor, tok_emb_w: torch.Tensor) -> torch.Tensor:
    return sidewinder_lm_head_argmax_decode_ref(h_pack, tok_emb_w)


def sidewinder_dense_swiglu_decode_torch(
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
    return sidewinder_dense_swiglu_decode_ref(
        h_pack,
        in_norm_w,
        w_gate,
        w_up,
        w_down,
        final_norm_w=final_norm_w,
        draft_w1=draft_w1,
        draft_w2=draft_w2,
        draft_row_idx=draft_row_idx,
        eps=eps,
    )
