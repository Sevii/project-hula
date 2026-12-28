"""ProbeLoop-50M paired perturbation probe looped transformer implementation.

Architecture (docs/probeloop50_spec.md v0.2):
  2 causal input blocks -> 4 shared cross-attention core blocks (reading frozen C = RMSNorm(E))
  -> 2 causal output blocks -> final RMSNorm -> tied LM head.
  Width 640, SwiGLU 2,240, GQA 10Q/5KV (d_head=64), 8,192 BPE, 4,096 ctx, RoPE 10,000.
  Probe controller P: 1,280 -> 80 -> 640 (bias-free GELU, nonzero init).
  Update controller U: 1,920 -> 160 -> 640 (bias-free GELU, zero-init output proj).
  Exact size: 50,054,400 trainable parameters (49,491,200 in warm-start without P/U).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

import models.probeloop50.kernels  # noqa: F401  # Ensure ProbeLoop ops are registered
from models.probeloop50.config import ProbeLoop50ModelConfig
from models.probeloop50.kernels.reference import feat_rms
from shared.blocks import RMSNorm, TransformerBlock, build_rope_cache, tensor_rms
from shared.kernels.registry import KernelConfig, get_op


@contextmanager
def _strict_fp32_core(device_type: str, strict_fp32: bool):
    """Run paired core evaluations and subtraction in strict IEEE FP32 (no autocast, no TF32)."""
    if not strict_fp32:
        yield
        return
    with torch.amp.autocast(device_type=device_type, enabled=False):
        if device_type == "cuda":
            prev_matmul = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            try:
                yield
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul
                torch.backends.cudnn.allow_tf32 = prev_cudnn
        else:
            yield


class ProbeController(nn.Module):
    """Bias-free GELU MLP P: 2d -> d/8 -> d (1,280 -> 80 -> 640)."""

    def __init__(self, d_model: int, bottleneck: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2 * d_model, bottleneck, bias=False)
        self.fc2 = nn.Linear(bottleneck, d_model, bias=False)

    def forward(self, hs: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hs)))


class UpdateController(nn.Module):
    """Bias-free GELU MLP U: 3d -> d/4 -> d (1,920 -> 160 -> 640); fc2 zero-initialized."""

    def __init__(self, d_model: int, bottleneck: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3 * d_model, bottleneck, bias=False)
        self.fc2 = nn.Linear(bottleneck, d_model, bias=False)

    def forward(self, uss: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(uss)))


class ProbeLoopKVCache:
    """Persistent KV cache for ProbeLoop-50M prefill & single-token decode.

    Stores 8 global KV banks (no sliding window):
      - 2 input causal self-attention layers (`inout_dtype`)
      - 4 core cross-attention layers projected ONCE from C = RMSNorm(E) (`core_dtype`)
      - 2 output causal self-attention layers (`inout_dtype`)
    Temporary probe branches never write to this cache.
    """

    def __init__(
        self,
        cfg: ProbeLoop50ModelConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        core_dtype: torch.dtype | None = None,
    ) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_seq_len = cfg.max_seq_len if max_seq_len is None else max_seq_len
        self.seq_len = 0
        self.inout_dtype = dtype
        self.core_dtype = (torch.float32 if cfg.strict_fp32_core else dtype) if core_dtype is None else core_dtype

        shape = (batch_size, cfg.n_kv_heads, self.max_seq_len, cfg.head_dim)
        self.in_k = [torch.empty(shape, dtype=self.inout_dtype, device=device) for _ in range(cfg.n_input_blocks)]
        self.in_v = [torch.empty(shape, dtype=self.inout_dtype, device=device) for _ in range(cfg.n_input_blocks)]
        self.core_k = [torch.empty(shape, dtype=self.core_dtype, device=device) for _ in range(cfg.n_core_blocks)]
        self.core_v = [torch.empty(shape, dtype=self.core_dtype, device=device) for _ in range(cfg.n_core_blocks)]
        self.out_k = [torch.empty(shape, dtype=self.inout_dtype, device=device) for _ in range(cfg.n_output_blocks)]
        self.out_v = [torch.empty(shape, dtype=self.inout_dtype, device=device) for _ in range(cfg.n_output_blocks)]

    def persistent_bytes(self) -> int:
        tensors = self.in_k + self.in_v + self.core_k + self.core_v + self.out_k + self.out_v
        return sum(t.numel() * t.element_size() for t in tensors)

    def update_in(self, idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + k.shape[2]
        self.in_k[idx][:, :, start_pos:end_pos, :] = k.to(self.inout_dtype)
        self.in_v[idx][:, :, start_pos:end_pos, :] = v.to(self.inout_dtype)
        return self.in_k[idx][:, :, :end_pos, :], self.in_v[idx][:, :, :end_pos, :]

    def update_core(self, idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + k.shape[2]
        self.core_k[idx][:, :, start_pos:end_pos, :] = k.to(self.core_dtype)
        self.core_v[idx][:, :, start_pos:end_pos, :] = v.to(self.core_dtype)
        return self.core_k[idx][:, :, :end_pos, :], self.core_v[idx][:, :, :end_pos, :]

    def update_out(self, idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + k.shape[2]
        self.out_k[idx][:, :, start_pos:end_pos, :] = k.to(self.inout_dtype)
        self.out_v[idx][:, :, start_pos:end_pos, :] = v.to(self.inout_dtype)
        return self.out_k[idx][:, :, :end_pos, :], self.out_v[idx][:, :, :end_pos, :]


def _apply_response_override(
    s_new: torch.Tensor,
    eval_override: dict[str, Any] | None,
) -> torch.Tensor:
    """Apply evaluation-time response scrambling to test whether signed response `s` is actually used."""
    if eval_override is None:
        return s_new
    mode = eval_override.get("mode")
    if mode != "scramble_s":
        return s_new
    b, t, d = s_new.shape
    gen = eval_override.get("generator")
    if t == 1:
        # During single-token decode (T=1), scramble across feature dimension deterministically
        perm_d = torch.randperm(d, generator=gen, device=s_new.device)
        return s_new[..., perm_d]
    n = int(eval_override.get("prompt_length", t))
    n = min(n, t)
    if n <= 1:
        perm_d = torch.randperm(d, generator=gen, device=s_new.device)
        return s_new[..., perm_d]
    out = s_new.clone()
    for bi in range(b):
        perm = torch.randperm(n, generator=gen, device=s_new.device)
        out[bi, :n] = s_new[bi, perm]
    return out


class ProbeLoop50Transformer(nn.Module):
    """Exact ProbeLoop-50M architecture supporting warm-start, paired probes, and all spec controls."""

    ARCH = "probeloop50"

    def __init__(
        self,
        cfg: ProbeLoop50ModelConfig,
        kernels: KernelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = KernelConfig() if kernels is None else kernels

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.input_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_input_blocks)])
        self.mem_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.core_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_core_blocks)])
        self.output_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_output_blocks)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        self.probe_controller: ProbeController | None = (
            ProbeController(cfg.d_model, cfg.probe_bottleneck) if cfg.has_probe_controller else None
        )
        self.update_controller: UpdateController | None = (
            UpdateController(cfg.d_model, cfg.update_bottleneck) if cfg.has_update_controller else None
        )

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> ProbeLoopKVCache:
        return ProbeLoopKVCache(self.cfg, batch_size=batch_size, max_seq_len=max_seq_len, dtype=dtype, device=device)

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        resid_std = std / math.sqrt(2.0 * self.cfg.n_distinct_blocks)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blocks in (self.input_blocks, self.core_blocks, self.output_blocks):
            for blk in blocks:
                nn.init.normal_(blk.wq.weight, mean=0.0, std=std)
                nn.init.normal_(blk.wk.weight, mean=0.0, std=std)
                nn.init.normal_(blk.wv.weight, mean=0.0, std=std)
                nn.init.normal_(blk.wo.weight, mean=0.0, std=resid_std)
                nn.init.normal_(blk.w_gate.weight, mean=0.0, std=std)
                nn.init.normal_(blk.w_up.weight, mean=0.0, std=std)
                nn.init.normal_(blk.w_down.weight, mean=0.0, std=resid_std)
                nn.init.ones_(blk.attn_norm.weight)
                nn.init.ones_(blk.mlp_norm.weight)
        nn.init.ones_(self.mem_norm.weight)
        nn.init.ones_(self.final_norm.weight)

        # Spec: Initialize P nonzero and ONLY U's output projection to zero.
        if self.probe_controller is not None:
            nn.init.normal_(self.probe_controller.fc1.weight, mean=0.0, std=std)
            nn.init.normal_(self.probe_controller.fc2.weight, mean=0.0, std=std)
        if self.update_controller is not None:
            nn.init.normal_(self.update_controller.fc1.weight, mean=0.0, std=std)
            nn.init.zeros_(self.update_controller.fc2.weight)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        """Spec: matrix weight decay 0.1 excluding norms."""
        decay_params: list[nn.Parameter] = []
        norm_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "norm" in name or name.endswith(".bias"):
                norm_params.append(param)
            else:
                decay_params.append(param)
        return [
            {"params": decay_params, "weight_decay": weight_decay, "lr_mult": 1.0, "group": "decay"},
            {"params": norm_params, "weight_decay": 0.0, "lr_mult": 1.0, "group": "no_decay_norms"},
        ]

    def load_from_warmstart_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load a Stage 1 warm-start checkpoint into ProbeLoop or any Stage 2 control."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys when loading warm-start state: {unexpected}")
        for key in missing:
            if not (key.startswith("probe_controller.") or key.startswith("update_controller.")):
                raise ValueError(f"Missing non-controller key when loading warm-start state: {key}")

    @staticmethod
    def _sdpa_causal_cross(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        t_q = q.shape[2]
        t_kv = k.shape[2]
        if t_q == 1:
            # Incremental decode: all cached keys 0..start_pos satisfy j <= t
            return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        if start_pos == 0 and t_q == t_kv:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        # Chunked prefill (start_pos > 0, t_q > 1): explicit j <= t causal mask
        q_pos = torch.arange(start_pos, start_pos + t_q, device=q.device).unsqueeze(1)
        k_pos = torch.arange(t_kv, device=q.device).unsqueeze(0)
        mask = k_pos <= q_pos  # [t_q, t_kv]
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)

    def _causal_self_block(
        self,
        blk: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: ProbeLoopKVCache | None,
        is_input: bool,
        block_idx: int,
        start_pos: int,
    ) -> torch.Tensor:
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        rope_b = self.kernels.backend_for("rope")
        swiglu_b = self.kernels.backend_for("swiglu")

        z_attn = blk.attn_norm(x, backend=rmsnorm_b)
        q, k, v = blk.project_qkv(z_attn, cos, sin, rope_b)
        if cache is not None:
            if is_input:
                k_att, v_att = cache.update_in(block_idx, k, v, start_pos)
            else:
                k_att, v_att = cache.update_out(block_idx, k, v, start_pos)
            attn_out = self._sdpa_causal_cross(q, k_att, v_att, start_pos)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + blk.attn_out_proj(attn_out)

        z_mlp = blk.mlp_norm(x, backend=rmsnorm_b)
        x = x + blk.mlp(z_mlp, swiglu_b)
        return x

    def _project_core_memory_kv(
        self,
        c_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: ProbeLoopKVCache | None,
        start_pos: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Project each core layer's (K, V) exclusively from frozen C = RMSNorm(E), once per forward."""
        rope_b = self.kernels.backend_for("rope")
        core_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for c_idx, blk in enumerate(self.core_blocks):
            k, v = blk.project_kv(c_mem, cos, sin, rope_b)
            if cache is not None:
                k, v = cache.update_core(c_idx, k, v, start_pos)
            core_kv.append((k, v))
        return core_kv

    def _eval_core(
        self,
        z: torch.Tensor,
        core_kv: list[tuple[torch.Tensor, torch.Tensor]],
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        """Apply the 4-block cross-attention residual core F(z, C) with NO final normalization inside F."""
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        rope_b = self.kernels.backend_for("rope")
        swiglu_b = self.kernels.backend_for("swiglu")
        b_z = z.shape[0]
        b_kv = core_kv[0][0].shape[0]
        repeat_batch = b_z // b_kv

        for c_idx, blk in enumerate(self.core_blocks):
            z_attn = blk.attn_norm(z, backend=rmsnorm_b)
            q = blk.project_q(z_attn, cos, sin, rope_b)
            k_c, v_c = core_kv[c_idx]
            if repeat_batch > 1:
                k_att = k_c.repeat(repeat_batch, 1, 1, 1)
                v_att = v_c.repeat(repeat_batch, 1, 1, 1)
            else:
                k_att, v_att = k_c, v_c
            attn_out = self._sdpa_causal_cross(q, k_att, v_att, start_pos)
            z = z + blk.attn_out_proj(attn_out)

            z_mlp = blk.mlp_norm(z, backend=rmsnorm_b)
            z = z + blk.mlp(z_mlp, swiglu_b)
        return z

    def _probe_round_core(
        self,
        h: torch.Tensor,
        s: torch.Tensor,
        core_kv_flat: tuple[torch.Tensor, ...],
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int,
        eval_override: dict[str, Any] | None,
        collect_diag: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any] | None]:
        """Single paired perturbation round (executed inside strict FP32 context)."""
        n_core = self.cfg.n_core_blocks
        core_kv = [(core_kv_flat[2 * i], core_kv_flat[2 * i + 1]) for i in range(n_core)]

        probe_pre_fn = get_op("probe_pre", self.kernels.backend_for("probe_pre"))
        probe_post_fn = get_op("probe_post", self.kernels.backend_for("probe_post"))

        if self.cfg.mode == "random_probe":
            v = torch.randn_like(h)
        else:
            assert self.probe_controller is not None
            v = self.probe_controller(torch.cat([h, s], dim=-1))

        u, a, h_pos, h_neg = probe_pre_fn(
            h,
            v,
            probe_scale=self.cfg.probe_scale,
            rms_eps=self.cfg.rms_eps,
            h_min_rms=self.cfg.h_min_rms,
        )

        # Fused paired core evaluation along batch dim [2B, T, D]
        h_pair = torch.cat([h_pos, h_neg], dim=0)
        y_pair = self._eval_core(h_pair, core_kv, cos, sin, start_pos)
        y_pos, y_neg = y_pair.chunk(2, dim=0)

        d, s_new, midpoint = probe_post_fn(
            y_pos,
            y_neg,
            u,
            a,
            response_clip=self.cfg.response_clip,
            rms_eps=self.cfg.rms_eps,
        )
        s_used = _apply_response_override(s_new, eval_override)

        zero_u = (eval_override is not None and eval_override.get("mode") == "zero_u")
        if self.cfg.mode == "mean_only" or self.update_controller is None or zero_u:
            u_delta = torch.zeros_like(h)
            h_new = midpoint
        else:
            u_raw = self.update_controller(torch.cat([u, s_used, s], dim=-1))
            u_delta = self.cfg.update_scale * u_raw
            h_new = midpoint + u_delta

        round_diag: dict[str, Any] | None = None
        if collect_diag:
            with torch.no_grad():
                d_rms_tok = feat_rms(d.detach())
                clip_frac = float((d_rms_tok > self.cfg.response_clip).float().mean().item())
                diff_raw = (y_pos.detach() - y_neg.detach())
                diff_sub = diff_raw - 2.0 * a.detach() * u.detach()
                cancel_ratio = tensor_rms(diff_sub) / max(1e-8, tensor_rms(diff_raw))
                h_rms_val = max(1e-8, tensor_rms(h))
                round_diag = {
                    "rms_h": h_rms_val,
                    "probe_a": float(a.detach().mean().item()),
                    "rms_d": tensor_rms(d),
                    "clip_frac": clip_frac,
                    "rms_s": tensor_rms(s_used),
                    "cancel_ratio": cancel_ratio,
                    "rel_u_update": tensor_rms(u_delta) / h_rms_val,
                    "midpoint_delta": tensor_rms(midpoint - h) / h_rms_val,
                    "_u": u.detach(),
                }
        return h_new, s_used, round_diag

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        cache: ProbeLoopKVCache | None = None,
        n_rounds: int | None = None,
        eval_override: dict[str, Any] | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(f"Sequence end_pos {end_pos} exceeds max_seq_len {self.cfg.max_seq_len}")

        cos = self.rope_cos[:, :, start_pos:end_pos, :]
        sin = self.rope_sin[:, :, start_pos:end_pos, :]

        diag: dict[str, Any] | None = {"rounds": [], "resid_rms": {}} if collect_diagnostics else None

        x = self.tok_emb(input_ids)
        if diag is not None:
            diag["resid_rms"]["embed"] = tensor_rms(x)

        # 1. Two causal input blocks -> E
        for i, blk in enumerate(self.input_blocks):
            x = self._causal_self_block(blk, x, cos, sin, cache=cache, is_input=True, block_idx=i, start_pos=start_pos)
            if diag is not None:
                diag["resid_rms"][f"in{i}"] = tensor_rms(x)

        e_in = x
        in_dtype = e_in.dtype

        # 2. Core execution (strict IEEE FP32 when strict_fp32_core=True)
        device_type = input_ids.device.type
        use_ckpt = self.training and self.cfg.grad_checkpoint_core and torch.is_grad_enabled()

        with _strict_fp32_core(device_type, self.cfg.strict_fp32_core):
            e_core = e_in.float() if self.cfg.strict_fp32_core else e_in
            c_mem = self.mem_norm(e_core, backend=self.kernels.backend_for("rmsnorm"))
            core_kv = self._project_core_memory_kv(c_mem, cos, sin, cache=cache, start_pos=start_pos)
            core_kv_flat = tuple(tensor for pair in core_kv for tensor in pair)

            if self.cfg.mode == "warmstart":
                h = self._eval_core(e_core, core_kv, cos, sin, start_pos)
                if diag is not None:
                    diag["resid_rms"]["core_r1"] = tensor_rms(h)
            elif self.cfg.mode == "ordinary_recurrence":
                rounds = self.cfg.eval_rounds if n_rounds is None else n_rounds
                h = e_core
                for r_idx in range(rounds):
                    if use_ckpt:
                        def _rec_fn(h_in: torch.Tensor, *kv_args: torch.Tensor) -> torch.Tensor:
                            kv_list = [(kv_args[2 * i], kv_args[2 * i + 1]) for i in range(self.cfg.n_core_blocks)]
                            return self._eval_core(h_in, kv_list, cos, sin, start_pos)

                        h = grad_checkpoint(_rec_fn, h, *core_kv_flat, use_reentrant=False)
                    else:
                        h = self._eval_core(h, core_kv, cos, sin, start_pos)
                    if diag is not None:
                        diag["resid_rms"][f"core_r{r_idx + 1}"] = tensor_rms(h)
            else:
                rounds = self.cfg.eval_rounds if n_rounds is None else n_rounds
                h = e_core
                s = torch.zeros_like(h)
                prev_u: torch.Tensor | None = None
                for r_idx in range(rounds):
                    if use_ckpt and not collect_diagnostics:
                        def _round_fn(
                            h_in: torch.Tensor,
                            s_in: torch.Tensor,
                            *kv_args: torch.Tensor,
                        ) -> tuple[torch.Tensor, torch.Tensor]:
                            h_o, s_o, _ = self._probe_round_core(
                                h_in, s_in, kv_args, cos, sin, start_pos, eval_override, False
                            )
                            return h_o, s_o

                        h, s = grad_checkpoint(_round_fn, h, s, *core_kv_flat, use_reentrant=False)
                        r_diag = None
                    else:
                        h, s, r_diag = self._probe_round_core(
                            h, s, core_kv_flat, cos, sin, start_pos, eval_override, collect_diagnostics
                        )
                    if diag is not None:
                        diag["resid_rms"][f"core_r{r_idx + 1}"] = tensor_rms(h)
                        if r_diag is not None:
                            u_cur = r_diag.pop("_u")
                            if prev_u is not None:
                                r_diag["probe_u_cos"] = float(
                                    F.cosine_similarity(
                                        prev_u.reshape(-1, prev_u.shape[-1]),
                                        u_cur.reshape(-1, u_cur.shape[-1]),
                                        dim=-1,
                                        eps=1e-8,
                                    )
                                    .mean()
                                    .item()
                                )
                            prev_u = u_cur
                            r_diag["round"] = r_idx + 1
                            diag["rounds"].append(r_diag)

        # 3. Only final committed states enter the 2 causal output blocks
        x = h.to(in_dtype) if x.dtype != h.dtype else h
        for o_idx, blk in enumerate(self.output_blocks):
            x = self._causal_self_block(blk, x, cos, sin, cache=cache, is_input=False, block_idx=o_idx, start_pos=start_pos)
            if diag is not None:
                diag["resid_rms"][f"out{o_idx}"] = tensor_rms(x)

        x = self.final_norm(x, backend=self.kernels.backend_for("rmsnorm"))
        if diag is not None:
            diag["resid_rms"]["final"] = tensor_rms(x)

        if cache is not None:
            cache.seq_len = end_pos

        return x, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: ProbeLoopKVCache | None = None,
        n_rounds: int | None = None,
        eval_override: dict[str, Any] | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        hidden, diag = self.forward_hidden(
            input_ids,
            cache=cache,
            n_rounds=n_rounds,
            eval_override=eval_override,
            collect_diagnostics=collect_diagnostics,
        )
        if targets is not None:
            ce_backend = self.kernels.backend_for("cross_entropy")
            if ce_backend == "torch":
                ce_fn = get_op("cross_entropy", "torch")
                loss = ce_fn(hidden, self.tok_emb.weight, targets)
                return None, loss, diag
            logits = F.linear(hidden, self.tok_emb.weight)
            ce_fn = get_op("cross_entropy", ce_backend)
            loss = ce_fn(logits, targets)
            return logits, loss, diag

        logits = F.linear(hidden, self.tok_emb.weight)
        return logits, None, diag
