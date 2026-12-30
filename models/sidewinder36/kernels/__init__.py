"""Sidewinder-36M (`sidewinder36`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.sidewinder36.kernels import reference, torch_ops
from models.sidewinder36.kernels.custom.wavefront_ops import (
    sidewinder_dense_swiglu_decode_custom,
    sidewinder_dual_ce_kl_loss_custom,
    sidewinder_lm_head_argmax_decode_custom,
    sidewinder_mlp_norm_delta_cat_custom,
    sidewinder_moe_permute_custom,
    sidewinder_moe_unpermute_add_custom,
    sidewinder_qk_norm_rope_custom,
    sidewinder_rmsnorm_custom,
    sidewinder_sigmoid_blend_custom,
    sidewinder_stage_rms_pair_cat_custom,
    sidewinder_swiglu_custom,
    sidewinder_swiglu_interleaved_custom,
    sidewinder_wavefront_attn_decode_custom,
    sidewinder_wavefront_moe_decode_custom,
    sidewinder_wavefront_sync_anchor_decode_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op("sidewinder_rmsnorm", reference.sidewinder_rmsnorm_ref, torch_ops.sidewinder_rmsnorm_torch)
register_op("sidewinder_swiglu", reference.sidewinder_swiglu_ref, torch_ops.sidewinder_swiglu_torch)
register_op(
    "sidewinder_swiglu_interleaved",
    reference.sidewinder_swiglu_interleaved_ref,
    torch_ops.sidewinder_swiglu_interleaved_torch,
)
register_op("sidewinder_qk_norm_rope", reference.sidewinder_qk_norm_rope_ref, torch_ops.sidewinder_qk_norm_rope_torch)
register_op(
    "sidewinder_stage_rms_pair_cat",
    reference.sidewinder_stage_rms_pair_cat_ref,
    torch_ops.sidewinder_stage_rms_pair_cat_torch,
)
register_op(
    "sidewinder_sigmoid_blend",
    reference.sidewinder_sigmoid_blend_ref,
    torch_ops.sidewinder_sigmoid_blend_torch,
)
register_op(
    "sidewinder_mlp_norm_delta_cat",
    reference.sidewinder_mlp_norm_delta_cat_ref,
    torch_ops.sidewinder_mlp_norm_delta_cat_torch,
)
register_op(
    "sidewinder_moe_permute",
    reference.sidewinder_moe_permute_ref,
    torch_ops.sidewinder_moe_permute_torch,
)
register_op(
    "sidewinder_moe_unpermute_add",
    reference.sidewinder_moe_unpermute_add_ref,
    torch_ops.sidewinder_moe_unpermute_add_torch,
)
register_op(
    "sidewinder_dual_ce_kl_loss",
    reference.sidewinder_dual_ce_kl_loss_ref,
    torch_ops.sidewinder_dual_ce_kl_loss_torch,
)
register_op(
    "sidewinder_wavefront_sync_anchor_decode",
    reference.sidewinder_wavefront_sync_anchor_decode_ref,
    torch_ops.sidewinder_wavefront_sync_anchor_decode_torch,
)
register_op(
    "sidewinder_wavefront_attn_decode",
    reference.sidewinder_wavefront_attn_decode_ref,
    torch_ops.sidewinder_wavefront_attn_decode_torch,
)
register_op(
    "sidewinder_wavefront_moe_decode",
    reference.sidewinder_wavefront_moe_decode_ref,
    torch_ops.sidewinder_wavefront_moe_decode_torch,
)
register_op(
    "sidewinder_lm_head_argmax_decode",
    reference.sidewinder_lm_head_argmax_decode_ref,
    torch_ops.sidewinder_lm_head_argmax_decode_torch,
)
register_op(
    "sidewinder_dense_swiglu_decode",
    reference.sidewinder_dense_swiglu_decode_ref,
    torch_ops.sidewinder_dense_swiglu_decode_torch,
)


def _rmsnorm_dispatch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.is_cuda:
        return sidewinder_rmsnorm_custom(x, weight, eps=eps)
    return torch_ops.sidewinder_rmsnorm_torch(x, weight, eps=eps)


def _swiglu_dispatch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda:
        return sidewinder_swiglu_custom(gate, up)
    return torch_ops.sidewinder_swiglu_torch(gate, up)


def _swiglu_interleaved_dispatch(gu: torch.Tensor) -> torch.Tensor:
    if gu.is_cuda:
        return sidewinder_swiglu_interleaved_custom(gu)
    return torch_ops.sidewinder_swiglu_interleaved_torch(gu)


def _qk_norm_rope_dispatch(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 32,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q_proj.is_cuda:
        return sidewinder_qk_norm_rope_custom(
            q_proj, k_proj, q_norm_w, k_norm_w, cos, sin, rotary_dim=rotary_dim, eps=eps
        )
    return torch_ops.sidewinder_qk_norm_rope_torch(
        q_proj, k_proj, q_norm_w, k_norm_w, cos, sin, rotary_dim=rotary_dim, eps=eps
    )


def _stage_rms_pair_cat_dispatch(
    h: torch.Tensor, stage_vec: torch.Tensor, anchor: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if h.is_cuda:
        return sidewinder_stage_rms_pair_cat_custom(h, stage_vec, anchor, eps=eps)
    return torch_ops.sidewinder_stage_rms_pair_cat_torch(h, stage_vec, anchor, eps=eps)


def _sigmoid_blend_dispatch(raw_gate: torch.Tensor, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    if h.is_cuda:
        return sidewinder_sigmoid_blend_custom(raw_gate, h, anchor)
    return torch_ops.sidewinder_sigmoid_blend_torch(raw_gate, h, anchor)


def _mlp_norm_delta_cat_dispatch(
    h: torch.Tensor, anchor: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if h.is_cuda:
        return sidewinder_mlp_norm_delta_cat_custom(h, anchor, norm_w, eps=eps)
    return torch_ops.sidewinder_mlp_norm_delta_cat_torch(h, anchor, norm_w, eps=eps)


def _moe_permute_dispatch(
    z_flat: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if z_flat.is_cuda:
        return sidewinder_moe_permute_custom(z_flat, idx, n_experts)
    return torch_ops.sidewinder_moe_permute_torch(z_flat, idx, n_experts)


def _moe_unpermute_add_dispatch(
    sorted_out: torch.Tensor,
    weights: torch.Tensor,
    tok_to_sorted: torch.Tensor,
    sorted_tok: torch.Tensor,
    h_resid: torch.Tensor,
    y_shared: torch.Tensor,
) -> torch.Tensor:
    if h_resid.is_cuda:
        return sidewinder_moe_unpermute_add_custom(
            sorted_out, weights, tok_to_sorted, sorted_tok, h_resid, y_shared
        )
    return torch_ops.sidewinder_moe_unpermute_add_torch(
        sorted_out, weights, tok_to_sorted, sorted_tok, h_resid, y_shared
    )


def _dual_ce_kl_loss_dispatch(
    z1: torch.Tensor,
    z4_det: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    weight_denom: float,
    w_stage1: float,
    w_kl: float,
    kl_temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if z1.is_cuda:
        return sidewinder_dual_ce_kl_loss_custom(
            z1, z4_det, targets, token_weights, weight_denom, w_stage1, w_kl, kl_temp
        )
    return torch_ops.sidewinder_dual_ce_kl_loss_torch(
        z1, z4_det, targets, token_weights, weight_denom, w_stage1, w_kl, kl_temp
    )


def _wf_sync_anchor_decode_dispatch(
    h_pack: torch.Tensor,
    anchor_pack: torch.Tensor,
    e_stage: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    stages: list[int],
    eps: float = 1e-6,
) -> torch.Tensor:
    if h_pack.is_cuda:
        return sidewinder_wavefront_sync_anchor_decode_custom(
            h_pack, anchor_pack, e_stage, w_down, w_up, b_up, stages, eps=eps
        )
    return torch_ops.sidewinder_wavefront_sync_anchor_decode_torch(
        h_pack, anchor_pack, e_stage, w_down, w_up, b_up, stages, eps=eps
    )


def _wf_attn_decode_dispatch(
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
    if h_pack.is_cuda:
        return sidewinder_wavefront_attn_decode_custom(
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
    return torch_ops.sidewinder_wavefront_attn_decode_torch(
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


def _wf_moe_decode_dispatch(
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
    if h_pack.is_cuda:
        return sidewinder_wavefront_moe_decode_custom(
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
    return torch_ops.sidewinder_wavefront_moe_decode_torch(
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


def _lm_head_argmax_decode_dispatch(h_pack: torch.Tensor, tok_emb_w: torch.Tensor) -> torch.Tensor:
    if h_pack.is_cuda:
        return sidewinder_lm_head_argmax_decode_custom(h_pack, tok_emb_w)
    return torch_ops.sidewinder_lm_head_argmax_decode_torch(h_pack, tok_emb_w)


def _dense_swiglu_decode_dispatch(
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
    if h_pack.is_cuda:
        return sidewinder_dense_swiglu_decode_custom(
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
    return torch_ops.sidewinder_dense_swiglu_decode_torch(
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


register_custom_kernel("sidewinder_rmsnorm", _rmsnorm_dispatch)
register_custom_kernel("sidewinder_swiglu", _swiglu_dispatch)
register_custom_kernel("sidewinder_swiglu_interleaved", _swiglu_interleaved_dispatch)
register_custom_kernel("sidewinder_qk_norm_rope", _qk_norm_rope_dispatch)
register_custom_kernel("sidewinder_stage_rms_pair_cat", _stage_rms_pair_cat_dispatch)
register_custom_kernel("sidewinder_sigmoid_blend", _sigmoid_blend_dispatch)
register_custom_kernel("sidewinder_mlp_norm_delta_cat", _mlp_norm_delta_cat_dispatch)
register_custom_kernel("sidewinder_moe_permute", _moe_permute_dispatch)
register_custom_kernel("sidewinder_moe_unpermute_add", _moe_unpermute_add_dispatch)
register_custom_kernel("sidewinder_dual_ce_kl_loss", _dual_ce_kl_loss_dispatch)
register_custom_kernel("sidewinder_wavefront_sync_anchor_decode", _wf_sync_anchor_decode_dispatch)
register_custom_kernel("sidewinder_wavefront_attn_decode", _wf_attn_decode_dispatch)
register_custom_kernel("sidewinder_wavefront_moe_decode", _wf_moe_decode_dispatch)
register_custom_kernel("sidewinder_lm_head_argmax_decode", _lm_head_argmax_decode_dispatch)
register_custom_kernel("sidewinder_dense_swiglu_decode", _dense_swiglu_decode_dispatch)
