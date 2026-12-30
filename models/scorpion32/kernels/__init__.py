"""Scorpion-32M (`scorpion32`) operator registry and Blackwell (sm_120) CUDA kernels."""

from __future__ import annotations

import torch

from models.scorpion32.kernels import reference, torch_ops
from models.scorpion32.kernels.custom.adversarial_ops import (
    scorpion_belief_orth_norm_custom,
    scorpion_belief_probe_orth_decode_custom,
    scorpion_lane_pool_custom,
    scorpion_mhc_read_norm_custom,
    scorpion_mlp_norm_delta_cat_custom,
    scorpion_moe_permute_custom,
    scorpion_moe_unpermute_add_custom,
    scorpion_q_norm_rope_custom,
    scorpion_referee_decode_custom,
    scorpion_referee_merge_delta_custom,
    scorpion_referee_rms_cat_custom,
    scorpion_skeptic_moe_decode_custom,
    scorpion_swiglu_interleaved_custom,
)
from shared.kernels.registry import register_custom_kernel, register_op

register_op("scorpion_mhc_read_norm", reference.scorpion_mhc_read_norm_ref, torch_ops.scorpion_mhc_read_norm_torch)
register_op("scorpion_q_norm_rope", reference.scorpion_q_norm_rope_ref, torch_ops.scorpion_q_norm_rope_torch)
register_op(
    "scorpion_belief_orth_norm", reference.scorpion_belief_orth_norm_ref, torch_ops.scorpion_belief_orth_norm_torch
)
register_op(
    "scorpion_mlp_norm_delta_cat",
    reference.scorpion_mlp_norm_delta_cat_ref,
    torch_ops.scorpion_mlp_norm_delta_cat_torch,
)
register_op("scorpion_moe_permute", reference.scorpion_moe_permute_ref, torch_ops.scorpion_moe_permute_torch)
register_op(
    "scorpion_swiglu_interleaved",
    reference.scorpion_swiglu_interleaved_ref,
    torch_ops.scorpion_swiglu_interleaved_torch,
)
register_op(
    "scorpion_moe_unpermute_add",
    reference.scorpion_moe_unpermute_add_ref,
    torch_ops.scorpion_moe_unpermute_add_torch,
)
register_op("scorpion_referee_rms_cat", reference.scorpion_referee_rms_cat_ref, torch_ops.scorpion_referee_rms_cat_torch)
register_op(
    "scorpion_referee_merge_delta",
    reference.scorpion_referee_merge_delta_ref,
    torch_ops.scorpion_referee_merge_delta_torch,
)
register_op("scorpion_lane_pool", reference.scorpion_lane_pool_ref, torch_ops.scorpion_lane_pool_torch)
register_op(
    "scorpion_belief_probe_orth_decode",
    reference.scorpion_belief_probe_orth_decode_ref,
    torch_ops.scorpion_belief_probe_orth_decode_torch,
)
register_op(
    "scorpion_skeptic_moe_decode",
    reference.scorpion_skeptic_moe_decode_ref,
    torch_ops.scorpion_skeptic_moe_decode_torch,
)
register_op("scorpion_referee_decode", reference.scorpion_referee_decode_ref, torch_ops.scorpion_referee_decode_torch)


def _mhc_rn_dispatch(lanes: torch.Tensor, alpha_a: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return scorpion_mhc_read_norm_custom(lanes, alpha_a, norm_w, eps=eps) if lanes.is_cuda else torch_ops.scorpion_mhc_read_norm_torch(lanes, alpha_a, norm_w, eps=eps)


def _q_rope_dispatch(q_proj: torch.Tensor, q_norm_w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int = 32, eps: float = 1e-6) -> torch.Tensor:
    return scorpion_q_norm_rope_custom(q_proj, q_norm_w, cos, sin, rotary_dim=rotary_dim, eps=eps) if q_proj.is_cuda else torch_ops.scorpion_q_norm_rope_torch(q_proj, q_norm_w, cos, sin, rotary_dim=rotary_dim, eps=eps)


def _belief_orth_dispatch(u_pos: torch.Tensor, tok_emb_w: torch.Tensor, top1_ids: torch.Tensor, attn_norm_w: torch.Tensor, mode_id: int = 0, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    return scorpion_belief_orth_norm_custom(u_pos, tok_emb_w, top1_ids, attn_norm_w, mode_id=mode_id, eps=eps) if u_pos.is_cuda else torch_ops.scorpion_belief_orth_norm_torch(u_pos, tok_emb_w, top1_ids, attn_norm_w, mode_id=mode_id, eps=eps)


def _mlp_ndc_dispatch(h: torch.Tensor, h_sync: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    return scorpion_mlp_norm_delta_cat_custom(h, h_sync, norm_w, eps=eps) if h.is_cuda else torch_ops.scorpion_mlp_norm_delta_cat_torch(h, h_sync, norm_w, eps=eps)


def _moe_perm_dispatch(z_flat: torch.Tensor, idx: torch.Tensor, n_experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return scorpion_moe_permute_custom(z_flat, idx, n_experts) if z_flat.is_cuda else torch_ops.scorpion_moe_permute_torch(z_flat, idx, n_experts)


def _swiglu_int_dispatch(gu: torch.Tensor) -> torch.Tensor:
    return scorpion_swiglu_interleaved_custom(gu) if gu.is_cuda else torch_ops.scorpion_swiglu_interleaved_torch(gu)


def _moe_unperm_dispatch(sorted_out: torch.Tensor, weights: torch.Tensor, tok_to_sorted: torch.Tensor, sorted_tok: torch.Tensor, h_resid: torch.Tensor, y_shared: torch.Tensor | None = None) -> torch.Tensor:
    return scorpion_moe_unpermute_add_custom(sorted_out, weights, tok_to_sorted, sorted_tok, h_resid, y_shared) if h_resid.is_cuda else torch_ops.scorpion_moe_unpermute_add_torch(sorted_out, weights, tok_to_sorted, sorted_tok, h_resid, y_shared)


def _ref_rms_dispatch(u_pos: torch.Tensor, u_neg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return scorpion_referee_rms_cat_custom(u_pos, u_neg, eps=eps) if u_pos.is_cuda else torch_ops.scorpion_referee_rms_cat_torch(u_pos, u_neg, eps=eps)


def _ref_merge_dispatch(gate_raw: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor, u_m: torch.Tensor, veto: bool = False) -> torch.Tensor:
    return scorpion_referee_merge_delta_custom(gate_raw, u_pos, u_neg, u_m, veto=veto) if u_pos.is_cuda else torch_ops.scorpion_referee_merge_delta_torch(gate_raw, u_pos, u_neg, u_m, veto=veto)


def _lane_pool_dispatch(lanes: torch.Tensor, w_ro: torch.Tensor, b_ro: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return scorpion_lane_pool_custom(lanes, w_ro, b_ro, eps=eps) if lanes.is_cuda else torch_ops.scorpion_lane_pool_torch(lanes, w_ro, b_ro, eps=eps)


def _belief_probe_dec_dispatch(u_pos: torch.Tensor, final_norm_w: torch.Tensor, tok_emb_w: torch.Tensor, sk_attn_norm_w: torch.Tensor, mode_id: int = 0, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return scorpion_belief_probe_orth_decode_custom(u_pos, final_norm_w, tok_emb_w, sk_attn_norm_w, mode_id=mode_id, eps=eps) if u_pos.is_cuda else torch_ops.scorpion_belief_probe_orth_decode_torch(u_pos, final_norm_w, tok_emb_w, sk_attn_norm_w, mode_id=mode_id, eps=eps)


def _skeptic_moe_dec_dispatch(e_neg: torch.Tensor, h_sync: torch.Tensor, mlp_norm_w: torch.Tensor, router_w: torch.Tensor, lb_bias: torch.Tensor, r_gate: torch.Tensor, r_up: torch.Tensor, r_down: torch.Tensor, frozen_e: int = -1, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    return scorpion_skeptic_moe_decode_custom(e_neg, h_sync, mlp_norm_w, router_w, lb_bias, r_gate, r_up, r_down, frozen_e=frozen_e, eps=eps) if e_neg.is_cuda else torch_ops.scorpion_skeptic_moe_decode_torch(e_neg, h_sync, mlp_norm_w, router_w, lb_bias, r_gate, r_up, r_down, frozen_e=frozen_e, eps=eps)


def _ref_dec_dispatch(u_pos: torch.Tensor, u_neg: torch.Tensor, u_m: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, b_up: torch.Tensor, veto: bool = False, eps: float = 1e-6) -> torch.Tensor:
    return scorpion_referee_decode_custom(u_pos, u_neg, u_m, w_down, w_up, b_up, veto=veto, eps=eps) if u_pos.is_cuda else torch_ops.scorpion_referee_decode_torch(u_pos, u_neg, u_m, w_down, w_up, b_up, veto=veto, eps=eps)


register_custom_kernel("scorpion_mhc_read_norm", _mhc_rn_dispatch)
register_custom_kernel("scorpion_q_norm_rope", _q_rope_dispatch)
register_custom_kernel("scorpion_belief_orth_norm", _belief_orth_dispatch)
register_custom_kernel("scorpion_mlp_norm_delta_cat", _mlp_ndc_dispatch)
register_custom_kernel("scorpion_moe_permute", _moe_perm_dispatch)
register_custom_kernel("scorpion_swiglu_interleaved", _swiglu_int_dispatch)
register_custom_kernel("scorpion_moe_unpermute_add", _moe_unperm_dispatch)
register_custom_kernel("scorpion_referee_rms_cat", _ref_rms_dispatch)
register_custom_kernel("scorpion_referee_merge_delta", _ref_merge_dispatch)
register_custom_kernel("scorpion_lane_pool", _lane_pool_dispatch)
register_custom_kernel("scorpion_belief_probe_orth_decode", _belief_probe_dec_dispatch)
register_custom_kernel("scorpion_skeptic_moe_decode", _skeptic_moe_dec_dispatch)
register_custom_kernel("scorpion_referee_decode", _ref_dec_dispatch)
