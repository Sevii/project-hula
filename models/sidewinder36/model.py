"""Sidewinder-36M (`36,281,216` params) — Diagonal Space-Time Wavefront Pipeline + Retro-Splice Rollback.

Architecture:
  - Front End (`6,655,616` params): Tied `Emb (8,192 x 512)`, `1 x Prelude (Blk_1024)`, Stage tags
    `E_stage [4, 512]`, and `SyncAnchor (64-dim convex anchor)` anchoring every stage to `h_prelude`.
  - Shared `2`-Block MoE Core `(C0, C1)` (`27,592,960` params): `2` distinct causal GQA (`8Q/4KV`, 50%
    Partial RoPE, per-head QK-RMSNorm) + `Exp_256(E=32, S=1, top_k=2)` blocks shared across `S = 4` stages
    (`R = 8` executed MoE core blocks total).
  - Stage-1 Fast Draft Adapter (`65,536` params): `W_d1 [64, 512]`, `W_d2 [512, 64]` aligning shallow
    Stage-1 states to the shared Exit Coda (`z_1`).
  - Shared Exit Coda (`1,967,104` params): `coda_norm + SwiGLU(1,280) + final_norm`.

Inference Modes (`decode_mode`):
  1. `wavefront_lossless`: Packs `M <= 4` staggered diagonal tokens `[tau@S0, tau-1@S1, tau-2@S2, tau-3@S3]`
     through `(C0, C1)` simultaneously, emits Stage-1 drafts at `R = 2` latency, verifies Stage-4 `R = 8`
     three ticks later, and performs an `O(1)` KV pointer rewind + lossless splice on mismatches.
  2. `serial_stage4`: Exact token-by-token Stage-4 cached decode (bit-identical greedy sequence control).
  3. `stage1_only`: Fast shallow Stage-1 draft decode with zero verification rollbacks.
"""

from __future__ import annotations

from contextlib import ExitStack, nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.sidewinder36.config import SIDEWINDER36_ARCH, Sidewinder36ModelConfig
from models.trapdoor24.model import (
    BurrowMicroMoEFFN,
    ConvexAnchorGate,
    DensePartialRoPEBlock,
    PerHeadRMSNorm,
    _cached_causal_sdpa,
    parameter_free_rms,
)
from shared.blocks import (
    RMSNorm,
    apply_partial_rope_single,
    build_intra_doc_block_mask,
    build_intra_doc_dense_mask,
    build_rope_cache,
    compute_doc_ids,
    intra_doc_sdpa,
)
from shared.kernels.registry import KernelConfig, get_op

DecodeMode = Literal["wavefront_lossless", "serial_stage4", "stage1_only"]


def _switch_rate(prev_idx: torch.Tensor, cur_idx: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    same = (prev_idx.unsqueeze(-1) == cur_idx.unsqueeze(-2)).any(dim=-1)
    if mask is not None and bool(mask.any().item()):
        same = same[mask]
    return float((~same).float().mean().item())


class Sidewinder36KVCache:
    """Fixed 9-bank (`Prelude` + `4 stages x 2 core blocks`) BF16 KV cache (`18.00 MiB` @ `B=1, T=2,048`)."""

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        n_kv_heads: int,
        head_dim: int,
        n_banks: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.n_banks = int(n_banks)
        self._seq_len = 0
        self.initialized_stages: int | None = None
        self.k_banks = torch.empty(
            (n_banks, batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype
        )
        self.v_banks = torch.empty(
            (n_banks, batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype
        )
        self._doc_ids: torch.Tensor | None = None
        self._eos_cumsum: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @seq_len.setter
    def seq_len(self, value: int) -> None:
        val = int(value)
        self._seq_len = val
        if val == 0:
            self.initialized_stages = None

    def update_doc_ids(self, input_ids: torch.Tensor, eos_id: int, start_pos: int) -> torch.Tensor:
        """Track per-position document IDs across cached chunks and return `[B, start_pos + T]`."""
        b, t = input_ids.shape
        end_pos = start_pos + t
        if self._doc_ids is None or self._eos_cumsum is None or self._doc_ids.device != input_ids.device:
            self._doc_ids = torch.zeros((self.batch_size, self.max_seq_len), dtype=torch.int32, device=input_ids.device)
            self._eos_cumsum = torch.zeros(
                (self.batch_size, self.max_seq_len), dtype=torch.int32, device=input_ids.device
            )
        is_eos = (input_ids == int(eos_id)).to(torch.int32)
        prev_eos = (
            torch.zeros((b, 1), dtype=torch.int32, device=input_ids.device)
            if start_pos == 0
            else self._eos_cumsum[:, start_pos - 1 : start_pos]
        )
        cs = prev_eos + is_eos.cumsum(dim=-1, dtype=torch.int32)
        self._eos_cumsum[:, start_pos:end_pos] = cs
        self._doc_ids[:, start_pos:end_pos] = cs - is_eos
        return self._doc_ids[:, :end_pos]

    def update(
        self, bank_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + k.shape[2]
        if end_pos > self.max_seq_len:
            raise ValueError(f"KV cache overflow: end_pos={end_pos} > max_seq_len={self.max_seq_len}")
        self.k_banks[bank_idx, :, :, start_pos:end_pos, :].copy_(k.to(self.k_banks.dtype))
        self.v_banks[bank_idx, :, :, start_pos:end_pos, :].copy_(v.to(self.v_banks.dtype))
        return self.k_banks[bank_idx, :, :, :end_pos, :], self.v_banks[bank_idx, :, :, :end_pos, :]

    def rewind(self, new_seq_len: int) -> None:
        """O(1) zero-copy integer cursor rewind for retro-splice rollbacks."""
        if not (0 <= new_seq_len <= self.max_seq_len):
            raise ValueError(f"Invalid rewind target new_seq_len={new_seq_len} (max={self.max_seq_len})")
        self.seq_len = int(new_seq_len)

    def persistent_bytes(self) -> int:
        return int(self.k_banks.numel() * self.k_banks.element_size() + self.v_banks.numel() * self.v_banks.element_size())


class SidewinderCoreBlock(nn.Module):
    """One shared MoE core block (`C0` or `C1`): Causal GQA + 50% Partial RoPE + `Exp_256(E=32, S=1, top_k=2)`."""

    def __init__(self, cfg: Sidewinder36ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_q_heads = int(cfg.n_q_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.head_dim = int(cfg.head_dim)
        self.rotary_dim = int(cfg.rotary_dim)
        self.n_rep = self.n_q_heads // self.n_kv_heads
        kv_dim = cfg.kv_dim

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)
        self.k_norm = PerHeadRMSNorm(cfg.head_dim, eps=cfg.rmsnorm_eps)

        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.moe = BurrowMicroMoEFFN(cfg.to_trapdoor_moe_config())

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        for proj in (self.wq, self.wk, self.wv):
            nn.init.normal_(proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.wo.weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.q_norm.weight)
        nn.init.ones_(self.k_norm.weight)
        nn.init.ones_(self.attn_norm.weight)
        nn.init.ones_(self.mlp_norm.weight)
        self.moe.reset_parameters(init_std, resid_std)

    def forward(
        self,
        h: torch.Tensor,
        anchor: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rmsnorm_backend: str,
        swiglu_backend: str,
        moe_decode_backend: str,
        block_mask: Any = None,
        dense_mask: torch.Tensor | None = None,
        cache: Sidewinder36KVCache | None = None,
        bank_idx: int = 1,
        start_pos: int = 0,
        frozen_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = h.shape
        z = self.attn_norm(h, rmsnorm_backend)
        q = self.wq(z).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(z).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_partial_rope_single(self.q_norm(q), cos, sin, self.rotary_dim)
        k = apply_partial_rope_single(self.k_norm(k), cos, sin, self.rotary_dim)

        if cache is not None:
            k_full, v_full = cache.update(bank_idx, k, v, start_pos)
            attn_out = _cached_causal_sdpa(q, k_full, v_full, start_pos, dense_mask=dense_mask)
        else:
            attn_out = intra_doc_sdpa(q, k, v, block_mask=block_mask, dense_mask=dense_mask, is_causal=True)

        h = h + self.wo(attn_out.transpose(1, 2).contiguous().view(b, t, d))
        zm = self.mlp_norm(h, rmsnorm_backend)
        d_moe, idx = self.moe(
            zm,
            h - anchor,
            swiglu_backend=swiglu_backend,
            moe_decode_backend=moe_decode_backend,
            frozen_idx=frozen_idx,
            track_load=False,
        )
        return h + d_moe, idx

    def forward_wavefront(
        self,
        h_pack: torch.Tensor,
        anchor_pack: torch.Tensor,
        cos_pack: torch.Tensor,
        sin_pack: torch.Tensor,
        *,
        cache: Sidewinder36KVCache,
        bank_indices: list[int],
        positions: list[int],
        rmsnorm_backend: str,
        swiglu_backend: str,
        moe_decode_backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance `M <= 4` staggered diagonal wavefront rows in one packed batch (`B = 1` decode).

        Args:
            h_pack: `[M, D]`
            anchor_pack: `[M, D]`
            cos_pack, sin_pack: `[M, 1, 1, rotary_dim // 2]`
            bank_indices: length-`M` list of KV bank indices (`1 + 2*s` for C0, `2 + 2*s` for C1)
            positions: length-`M` list of absolute token positions `[tau, tau-1, ...]`
        """
        m, d = h_pack.shape
        z = self.attn_norm(h_pack, rmsnorm_backend)  # [M, D]
        q = self.wq(z).view(m, 1, self.n_q_heads, self.head_dim).transpose(1, 2)  # [M, H_q, 1, hd]
        k = self.wk(z).view(m, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [M, H_kv, 1, hd]
        v = self.wv(z).view(m, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_partial_rope_single(self.q_norm(q), cos_pack, sin_pack, self.rotary_dim)
        k = apply_partial_rope_single(self.k_norm(k), cos_pack, sin_pack, self.rotary_dim)

        # In-place per-row KV bank write + zero-copy GQA attention against bank[bank_idx][0..pos]
        enable_gqa = self.n_rep > 1
        attn_rows: list[torch.Tensor] = []
        for r in range(m):
            k_full, v_full = cache.update(bank_indices[r], k[r : r + 1], v[r : r + 1], positions[r])
            out_r = F.scaled_dot_product_attention(
                q[r : r + 1], k_full, v_full, is_causal=False, enable_gqa=enable_gqa
            )
            attn_rows.append(out_r.transpose(1, 2).contiguous().view(1, d))

        attn_pack = torch.cat(attn_rows, dim=0)  # [M, D]
        h_pack = h_pack + self.wo(attn_pack)

        zm = self.mlp_norm(h_pack, rmsnorm_backend).unsqueeze(0)  # [1, M, D]
        delta_pack = (h_pack - anchor_pack).unsqueeze(0)
        # On CUDA custom backend, N==1 and N>1 dispatch different kernels in trapdoor_moe_decode;
        # use the exact same M=1 kernel path per row only when custom CUDA decode is active with m > 1.
        if m > 1 and moe_decode_backend != "torch" and zm.is_cuda:
            moe_rows = []
            idx_rows = []
            for r in range(m):
                dm_r, ix_r = self.moe(
                    zm[:, r : r + 1, :],
                    delta_pack[:, r : r + 1, :],
                    swiglu_backend=swiglu_backend,
                    moe_decode_backend=moe_decode_backend,
                    track_load=False,
                )
                moe_rows.append(dm_r)
                idx_rows.append(ix_r)
            d_moe = torch.cat(moe_rows, dim=1)
            idx = torch.cat(idx_rows, dim=1)
        else:
            d_moe, idx = self.moe(
                zm,
                delta_pack,
                swiglu_backend=swiglu_backend,
                moe_decode_backend=moe_decode_backend,
                track_load=False,
            )
        return h_pack + d_moe.squeeze(0), idx


class Stage1DraftAdapter(nn.Module):
    """Residual bottleneck `W_d1 [64, 512], W_d2 [512, 64]` aligning Stage-1 states to the shared Coda."""

    def __init__(self, d_model: int, bottleneck: int, *, init_std: float = 0.02, out_init_std: float = 1e-4, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.w_d1 = nn.Linear(d_model, bottleneck, bias=False)
        self.w_d2 = nn.Linear(bottleneck, d_model, bias=False)
        nn.init.normal_(self.w_d1.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_d2.weight, mean=0.0, std=out_init_std)

    def forward(self, h1: torch.Tensor) -> torch.Tensor:
        return self.w_d2(F.silu(self.w_d1(parameter_free_rms(h1, self.eps))))


class SidewinderCoda(nn.Module):
    """Shared token-wise Exit Coda (`coda_norm + SwiGLU(1,280) + final_norm`)."""

    def __init__(self, cfg: Sidewinder36ModelConfig) -> None:
        super().__init__()
        self.coda_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff_coda, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff_coda, bias=False)
        self.w_down = nn.Linear(cfg.d_ff_coda, cfg.d_model, bias=False)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)

        nn.init.ones_(self.coda_norm.weight)
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=cfg.init_std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=cfg.init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=cfg.residual_init_std)
        nn.init.ones_(self.final_norm.weight)

    def forward(self, h: torch.Tensor, *, rmsnorm_backend: str, swiglu_backend: str) -> torch.Tensor:
        z = self.coda_norm(h, rmsnorm_backend)
        swiglu_fn = get_op("swiglu", swiglu_backend)  # type: ignore[arg-type]
        return self.final_norm(h + self.w_down(swiglu_fn(self.w_gate(z), self.w_up(z))), rmsnorm_backend)


class Sidewinder36Transformer(nn.Module):
    """Sidewinder-36M (`36,281,216` params) — Diagonal Space-Time Wavefront Pipeline + Retro-Splice Rollback."""

    ARCH = SIDEWINDER36_ARCH
    prefix_cycles = 4
    uses_microbatch_aux = True
    uses_aux_token_weights = True
    uses_global_aux_weight_norm = True

    def __init__(self, cfg: Sidewinder36ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.kernels = kernels or KernelConfig()
        self._last_microbatch_aux: torch.Tensor | None = None
        self._last_dual_stats: dict[str, float] = {}

        # Front End: Tied Emb + 1 x Prelude (Blk_1024) + Stage tags E_stage [4, 512] + SyncAnchor
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=cfg.init_std)

        td_cfg = cfg.to_trapdoor_moe_config()
        self.prelude = DensePartialRoPEBlock(td_cfg, cfg.d_ff_prelude)
        self._init_prelude(cfg.init_std, cfg.residual_init_std)

        self.e_stage = nn.Parameter(torch.empty(cfg.n_stages, cfg.d_model))
        nn.init.normal_(self.e_stage, mean=0.0, std=cfg.init_std)

        self.sync_anchor = ConvexAnchorGate(
            cfg.d_model, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, cfg.rmsnorm_eps
        )

        # Shared 2-Block MoE Core (C0, C1)
        self.core_blocks = nn.ModuleList([SidewinderCoreBlock(cfg) for _ in range(cfg.n_core_blocks)])

        # Stage-1 Fast Draft Adapter + Shared Exit Coda
        self.draft_adapter = Stage1DraftAdapter(
            cfg.d_model,
            cfg.draft_bottleneck,
            init_std=cfg.init_std,
            out_init_std=cfg.draft_adapter_init_std,
            eps=cfg.rmsnorm_eps,
        )
        self.coda = SidewinderCoda(cfg)

        # RoPE buffers (matching Trapdoor24 frequency spectrum via `head_dim`)
        rcos, rsin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", rcos, persistent=False)
        self.register_buffer("rope_sin", rsin, persistent=False)
        self._block_mask_fn = None

    def _init_prelude(self, init_std: float, resid_std: float) -> None:
        for proj in (self.prelude.wq, self.prelude.wk, self.prelude.wv, self.prelude.w_gate, self.prelude.w_up):
            nn.init.normal_(proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.prelude.wo.weight, mean=0.0, std=resid_std)
        nn.init.normal_(self.prelude.w_down.weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.prelude.attn_norm.weight)
        nn.init.ones_(self.prelude.mlp_norm.weight)
        nn.init.ones_(self.prelude.q_norm.weight)
        nn.init.ones_(self.prelude.k_norm.weight)

    @property
    def primary_ce_weight(self) -> float:
        return float(self.cfg.loss_w_stage4)

    def consume_microbatch_aux_loss(self) -> torch.Tensor | None:
        loss = self._last_microbatch_aux
        self._last_microbatch_aux = None
        return loss

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        **_kwargs: Any,
    ) -> Sidewinder36KVCache:
        dev = self.tok_emb.weight.device if device is None else torch.device(device)
        dt = self.tok_emb.weight.dtype if dtype is None else dtype
        if dt == torch.float32 and dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
        t_max = self.cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
        return Sidewinder36KVCache(
            batch_size=batch_size,
            max_seq_len=t_max,
            n_kv_heads=self.cfg.n_kv_heads,
            head_dim=self.cfg.head_dim,
            n_banks=self.cfg.n_kv_banks,
            device=dev,
            dtype=dt,
        )

    def _document_mask(self, doc_ids: torch.Tensor):
        if self._block_mask_fn is None:
            self._block_mask_fn = torch.compile(build_intra_doc_block_mask)
        return self._block_mask_fn(doc_ids)

    def _moe_weight_cache(self, device: torch.device, *, n_tokens: int, stages: int):
        if stages <= 0 or n_tokens <= 1 or not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        stack = ExitStack()
        for blk in self.core_blocks:
            stack.enter_context(blk.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True))
        return stack

    @torch.no_grad()
    def reset_load_stats(self) -> None:
        for blk in self.core_blocks:
            blk.moe.reset_load_stats()

    @torch.no_grad()
    def update_load_balance_biases(self, eta: float, *, zero_center: bool = False) -> dict[str, float]:
        per_block: list[dict[str, float]] = []
        for blk in self.core_blocks:
            per_block.append(blk.moe.update_load_balance_bias(eta, zero_center=zero_center))
        if not per_block:
            return {"load_entropy": 1.0, "load_min": 0.0, "load_max": 0.0, "rel_load_max": 0.0}
        out = {
            "load_entropy": sum(s["load_entropy"] for s in per_block) / len(per_block),
            "load_min": min(s["load_min"] for s in per_block),
            "load_max": max(s["load_max"] for s in per_block),
            "rel_load_max": max(s["rel_load_max"] for s in per_block),
            "bias_mean": sum(s["bias_mean"] for s in per_block) / len(per_block),
            "bias_std": sum(s["bias_std"] for s in per_block) / len(per_block),
            "bias_clamp_frac": max(s["bias_clamp_frac"] for s in per_block),
        }
        for i, s in enumerate(per_block):
            out[f"c{i}_load_entropy"] = s["load_entropy"]
            out[f"c{i}_rel_load_max"] = s["rel_load_max"]
        return out

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW parameter groups adhering strictly to Section 1.2 & Section 8.2 rules."""
        muon_outer: list[nn.Parameter] = [
            self.prelude.wq.weight,
            self.prelude.wk.weight,
            self.prelude.wv.weight,
            self.prelude.wo.weight,
            self.prelude.w_gate.weight,
            self.prelude.w_up.weight,
            self.prelude.w_down.weight,
            self.coda.w_gate.weight,
            self.coda.w_up.weight,
            self.coda.w_down.weight,
        ]
        muon_core: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = [
            self.sync_anchor.w_down.weight,
            self.sync_anchor.w_up.weight,
            self.draft_adapter.w_d1.weight,
            self.draft_adapter.w_d2.weight,
        ]
        adam_nodecay: list[nn.Parameter] = [
            self.tok_emb.weight,
            self.e_stage,
            self.sync_anchor.w_up.bias,
            self.prelude.attn_norm.weight,
            self.prelude.mlp_norm.weight,
            self.prelude.q_norm.weight,
            self.prelude.k_norm.weight,
            self.coda.coda_norm.weight,
            self.coda.final_norm.weight,
        ]

        for blk in self.core_blocks:
            muon_core.extend(
                [
                    blk.wq.weight,
                    blk.wk.weight,
                    blk.wv.weight,
                    blk.wo.weight,
                    blk.moe.shared_w_gate.weight,
                    blk.moe.shared_w_up.weight,
                    blk.moe.shared_w_down.weight,
                    blk.moe.w_gate,
                    blk.moe.w_up,
                    blk.moe.w_down,
                ]
            )
            adam_decay.append(blk.moe.router.weight)
            adam_nodecay.extend(
                [
                    blk.attn_norm.weight,
                    blk.mlp_norm.weight,
                    blk.q_norm.weight,
                    blk.k_norm.weight,
                ]
            )

        groups: list[dict[str, Any]] = []
        if use_muon:
            groups.append({"params": muon_outer, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": 1.0})
            groups.append(
                {"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult}
            )
        else:
            adam_decay = muon_outer + muon_core + adam_decay
        if adam_decay:
            groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def _compute_dual_aux_loss(
        self,
        h_stage1: torch.Tensor,
        h_stage4_out: torch.Tensor,
        targets: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None,
        token_weights: torch.Tensor | None,
        weight_denom: float | None = None,
        rmsnorm_b: str,
        swiglu_b: str,
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        """Compute `w_s1 * CE(z_1, y) + w_kl * T^2 * KL(softmax(z_4.detach()/T) || softmax(z_1/T))`."""
        b, t, _ = h_stage1.shape
        device = h_stage1.device
        if valid_mask is not None:
            mask = valid_mask.to(device=device, dtype=torch.bool)
        else:
            mask = targets.ne(-100)
        if token_weights is not None:
            w_tok = token_weights.to(device=device, dtype=torch.float32) * mask.float()
        else:
            w_tok = mask.float()
        w_sum = w_tok.sum()
        if not bool((w_sum > 0).item()):
            return None, {}

        h_draft = h_stage1 + self.draft_adapter(h_stage1)
        h_draft_out = self.coda(h_draft, rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b)
        emb_w = self.tok_emb.weight

        z1 = F.linear(h_draft_out, emb_w)
        with torch.no_grad():
            z4_det = F.linear(h_stage4_out.detach(), emb_w)

        with torch.autocast(device_type=device.type, enabled=False):
            z1_f = z1.float()
            z4_f = z4_det.float()
            flat_mask = (w_tok > 0).reshape(-1)
            flat_w = w_tok.reshape(-1)[flat_mask]
            flat_z1 = z1_f.reshape(b * t, -1)[flat_mask]
            flat_z4 = z4_f.reshape(b * t, -1)[flat_mask]
            flat_y = targets.reshape(-1)[flat_mask].long()
            norm_w = (
                torch.tensor(float(weight_denom), dtype=torch.float32, device=device).clamp_min(1e-6)
                if weight_denom is not None
                else flat_w.sum().clamp_min(1e-6)
            )

            ce1_per = F.cross_entropy(flat_z1, flat_y, reduction="none")
            ce1 = (ce1_per * flat_w).sum() / norm_w

            temp = float(self.cfg.kl_temp)
            log_p1 = F.log_softmax(flat_z1 / temp, dim=-1)
            p4 = F.softmax(flat_z4 / temp, dim=-1)
            # Forward KL(p4 || p1) = sum p4 * (log p4 - log p1)
            log_p4 = F.log_softmax(flat_z4 / temp, dim=-1)
            kl_per = (p4 * (log_p4 - log_p1)).sum(dim=-1)
            kl = (kl_per * flat_w).sum() / norm_w

            aux = float(self.cfg.loss_w_stage1) * ce1 + float(self.cfg.loss_w_kl) * (temp * temp) * kl
            with torch.no_grad():
                agree = (flat_z1.argmax(dim=-1) == flat_z4.argmax(dim=-1)).float().mean().item()
            stats = {
                "stage1_ce": float(ce1.detach().item()),
                "stage1_kl": float(kl.detach().item()),
                "stage1_stage4_agree": float(agree),
            }
        return aux, stats

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Sidewinder36KVCache | None = None,
        prefix_only: bool = False,
        decode_mode: DecodeMode = "serial_stage4",
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
        aux_token_weights: torch.Tensor | None = None,
        aux_weight_denom: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        """Run Sidewinder-36M returning `(final_hidden, stage1_hidden_or_None, diagnostics)`."""
        del aux_roles, aux_domains
        if decode_mode not in get_args(DecodeMode):
            raise ValueError(f"Unknown decode_mode {decode_mode!r}")

        self._last_microbatch_aux = None
        self._last_dual_stats = {}

        b, t = input_ids.shape
        valid_bool: torch.Tensor | None = None
        diag_mask: torch.Tensor | None = None
        if active_mask is not None:
            valid_bool = active_mask.to(device=input_ids.device, dtype=torch.bool)
            if valid_bool.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(valid_bool.shape)}")
            diag_mask = valid_bool if bool(valid_bool.any().item()) else None

        if decode_mode == "stage1_only":
            c_req = 1
        else:
            c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)

        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        if c_req < 0 or c_req > self.cfg.n_stages or end_pos > self.cfg.max_seq_len:
            raise ValueError(
                f"Invalid stages={c_req} (max {self.cfg.n_stages}) or end_pos={end_pos} (max {self.cfg.max_seq_len})"
            )
        if cache is not None:
            if cache.batch_size != b or end_pos > cache.max_seq_len or cache.n_banks != self.cfg.n_kv_banks:
                raise ValueError("Incompatible Sidewinder36KVCache shape or overflow")
            if start_pos > 0 and cache.initialized_stages is not None and c_req > cache.initialized_stages:
                raise ValueError(
                    f"Cannot run cycles={c_req} on cache initialized only through {cache.initialized_stages} stages"
                )

        cos = self.rope_cos[:, :, start_pos:end_pos, :]
        sin = self.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is not None:
            all_doc_ids = cache.update_doc_ids(input_ids, self.cfg.eos_id, start_pos)
            if use_intra:
                q_doc = all_doc_ids[:, start_pos:end_pos]
                same_doc = q_doc[:, :, None] == all_doc_ids[:, None, :]
                if t == 1:
                    dense_mask = same_doc[:, None, :, :]
                else:
                    q_pos = torch.arange(start_pos, end_pos, device=input_ids.device).view(t, 1)
                    k_pos = torch.arange(end_pos, device=input_ids.device).view(1, end_pos)
                    dense_mask = (same_doc & (k_pos <= q_pos))[:, None, :, :]
        elif use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        # 1. Prelude (KV bank 0)
        e_prelude = self.prelude(
            self.tok_emb(input_ids),
            cos,
            sin,
            rmsnorm_backend=rmsnorm_b,
            swiglu_backend=swiglu_b,
            block_mask=block_mask,
            dense_mask=dense_mask,
            cache=cache,
            bank_idx=0,
            start_pos=start_pos,
        )

        # 2. S stages of shared MoE Core blocks (`0..n_core_blocks-1`)
        h = e_prelude
        h_stage1: torch.Tensor | None = None
        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled() and not return_diagnostics
        first_idx: list[torch.Tensor | None] = [None] * self.cfg.n_core_blocks
        prev_idx: list[torch.Tensor | None] = [None] * self.cfg.n_core_blocks
        switch_rates: list[float] = []
        rel_deltas: list[float] = []

        with self._moe_weight_cache(input_ids.device, n_tokens=b * t, stages=c_req):
            for s in range(c_req):
                h_prev = h if return_diagnostics else None
                stage_tag = self.e_stage[s].to(h.dtype).view(1, 1, self.cfg.d_model)
                bank_base = 1 + s * self.cfg.n_core_blocks

                def _run_stage(h_in, anchor_in, tag_in, *frozen_blocks):
                    x_s, _ = self.sync_anchor(h_in + tag_in, anchor_in)
                    idxs: list[torch.Tensor] = []
                    for bi, blk in enumerate(self.core_blocks):
                        x_s, idx_b = blk(
                            x_s,
                            anchor_in,
                            cos,
                            sin,
                            rmsnorm_backend=rmsnorm_b,
                            swiglu_backend=swiglu_b,
                            moe_decode_backend=moe_dec_b,
                            block_mask=block_mask,
                            dense_mask=dense_mask,
                            cache=cache,
                            bank_idx=bank_base + bi,
                            start_pos=start_pos,
                            frozen_idx=frozen_blocks[bi],
                        )
                        idxs.append(idx_b)
                    return (x_s, *idxs)

                frozen_for_stage = [
                    first_idx[bi] if (freeze_burrow1_routing and s > 0) else None
                    for bi in range(len(self.core_blocks))
                ]
                if use_ckpt and cache is None:
                    stage_out = checkpoint(
                        _run_stage, h, e_prelude, stage_tag, *frozen_for_stage, use_reentrant=False
                    )
                else:
                    stage_out = _run_stage(h, e_prelude, stage_tag, *frozen_for_stage)
                h = stage_out[0]
                stage_idxs = stage_out[1:]

                for bi, idx_b in enumerate(stage_idxs):
                    if track_load:
                        self.core_blocks[bi].moe.record_load(idx_b, valid_bool)
                    if s == 0:
                        first_idx[bi] = idx_b.detach()
                    if return_diagnostics:
                        if prev_idx[bi] is not None:
                            switch_rates.append(_switch_rate(prev_idx[bi], idx_b, diag_mask))
                        prev_idx[bi] = idx_b.detach()

                if return_diagnostics and h_prev is not None:
                    with torch.no_grad():
                        cur_f = h.detach().float()
                        prev_f = h_prev.detach().float()
                        if diag_mask is not None:
                            cur_f = cur_f[diag_mask]
                            prev_f = prev_f[diag_mask]
                        delta_rms = (cur_f - prev_f).pow(2).mean().sqrt()
                        cur_rms = cur_f.pow(2).mean().sqrt().clamp_min(1e-6)
                        rel_deltas.append(float((delta_rms / cur_rms).item()))

                if s == 0:
                    h_stage1 = h

        if cache is not None:
            cache.seq_len = end_pos
            if start_pos == 0 or cache.initialized_stages is None:
                cache.initialized_stages = c_req
            else:
                cache.initialized_stages = min(cache.initialized_stages, c_req)
        if prefix_only:
            return None, None, None

        # 3. Shared Exit Coda
        if c_req == 1:
            assert h_stage1 is not None
            h_out = self.coda(
                h_stage1 + self.draft_adapter(h_stage1), rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b
            )
            h_mid_out = h_out
        else:
            h_out = self.coda(h, rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b)
            h_mid_out = None

        # 4. Self-Aligning Stage-1 CE + Forward-KL auxiliary loss (when training through Stage 4)
        if (
            self.training
            and torch.is_grad_enabled()
            and aux_targets is not None
            and h_stage1 is not None
            and c_req >= self.cfg.n_stages
            and (self.cfg.loss_w_stage1 > 0.0 or self.cfg.loss_w_kl > 0.0)
        ):
            aux_loss, dual_stats = self._compute_dual_aux_loss(
                h_stage1,
                h_out,
                aux_targets,
                valid_mask=valid_bool,
                token_weights=aux_token_weights,
                weight_denom=aux_weight_denom,
                rmsnorm_b=rmsnorm_b,
                swiglu_b=swiglu_b,
            )
            self._last_microbatch_aux = aux_loss
            self._last_dual_stats = dual_stats

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                ep_f = e_prelude.detach().float()
                hf_f = h.detach().float()
                if diag_mask is not None:
                    ep_act = ep_f[diag_mask]
                    hf_act = hf_f[diag_mask]
                else:
                    ep_act = ep_f.reshape(-1, self.cfg.d_model)
                    hf_act = hf_f.reshape(-1, self.cfg.d_model)

                stage1_agree = 1.0
                if h_stage1 is not None and c_req >= 2:
                    h_d1 = self.coda(
                        h_stage1.detach() + self.draft_adapter(h_stage1.detach()),
                        rmsnorm_backend=rmsnorm_b,
                        swiglu_backend=swiglu_b,
                    )
                    z1_d = F.linear(h_d1, self.tok_emb.weight)
                    z4_d = F.linear(h_out.detach(), self.tok_emb.weight)
                    match = (z1_d.argmax(dim=-1) == z4_d.argmax(dim=-1)).float()
                    if diag_mask is not None:
                        match = match[diag_mask]
                    stage1_agree = float(match.mean().item())

                diag = {
                    "stages": c_req,
                    "cycles": c_req,
                    "executed_core_blocks": c_req * self.cfg.n_core_blocks,
                    "decode_mode": decode_mode,
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                    "stage1_stage4_agree": stage1_agree,
                    "prelude_rms": float(ep_act.pow(2).mean().sqrt().item()),
                    "final_stage_rms": float(hf_act.pow(2).mean().sqrt().item()),
                }

        return h_out, h_mid_out, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        cycles: int | None = None,
        cache: Sidewinder36KVCache | None = None,
        prefix_only: bool = False,
        decode_mode: DecodeMode = "serial_stage4",
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        aux_targets: torch.Tensor | None = None,
        aux_roles: torch.Tensor | None = None,
        aux_domains: list[str] | None = None,
        aux_token_weights: torch.Tensor | None = None,
        aux_weight_denom: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        """Forward pass returning `(logits, loss_or_None, diagnostics)`."""
        # When called directly with `targets` (outside mantis50/training.py), compute full joint dual loss!
        standalone_dual = (
            self.training
            and torch.is_grad_enabled()
            and targets is not None
            and aux_targets is None
        )
        eff_aux_targets = targets if standalone_dual else aux_targets
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            decode_mode=decode_mode,
            return_diagnostics=return_diagnostics,
            freeze_burrow1_routing=freeze_burrow1_routing,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
            aux_targets=eff_aux_targets,
            aux_roles=aux_roles,
            aux_domains=aux_domains,
            aux_token_weights=aux_token_weights,
            aux_weight_denom=aux_weight_denom,
        )
        if prefix_only or h_out is None:
            return None, None, diag

        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce4 = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
            if standalone_dual:
                aux_loss = self.consume_microbatch_aux_loss()
                loss = float(self.cfg.loss_w_stage4) * ce4 + (aux_loss if aux_loss is not None else 0.0)
            else:
                loss = ce4
        return logits, loss, diag

    @torch.no_grad()
    def _prelude_step(self, token_id: int, pos: int, cache: Sidewinder36KVCache) -> torch.Tensor:
        """Execute Prelude on a single token at `pos` (writes KV bank 0), returning `[1, D]`."""
        tok_t = torch.tensor([[token_id]], dtype=torch.long, device=self.tok_emb.weight.device)
        cos = self.rope_cos[:, :, pos : pos + 1, :]
        sin = self.rope_sin[:, :, pos : pos + 1, :]
        e = self.prelude(
            self.tok_emb(tok_t),
            cos,
            sin,
            rmsnorm_backend=self.kernels.backend_for("rmsnorm"),
            swiglu_backend=self.kernels.backend_for("swiglu"),
            cache=cache,
            bank_idx=0,
            start_pos=pos,
        )
        return e[0]  # [1, D]

    @torch.no_grad()
    def _wavefront_step(
        self,
        h_pack: torch.Tensor,
        anchor_pack: torch.Tensor,
        stages: list[int],
        positions: list[int],
        cache: Sidewinder36KVCache,
    ) -> torch.Tensor:
        """Advance `M <= 4` staggered diagonal wavefront rows through `SyncAnchor + C0 + C1` in one pack."""
        device = h_pack.device
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")

        stage_idx = torch.tensor(stages, dtype=torch.long, device=device)
        pos_idx = torch.tensor(positions, dtype=torch.long, device=device)

        x_in = h_pack + self.e_stage[stage_idx].to(h_pack.dtype)
        x_pack, _ = self.sync_anchor(x_in, anchor_pack)

        # Gather staggered RoPE frequencies `[M, 1, 1, rotary_dim // 2]`
        cos_pack = self.rope_cos[0, 0, pos_idx].view(len(positions), 1, 1, -1)
        sin_pack = self.rope_sin[0, 0, pos_idx].view(len(positions), 1, 1, -1)

        for bi, blk in enumerate(self.core_blocks):
            banks = [1 + s * self.cfg.n_core_blocks + bi for s in stages]
            x_pack, _ = blk.forward_wavefront(
                x_pack,
                anchor_pack,
                cos_pack,
                sin_pack,
                cache=cache,
                bank_indices=banks,
                positions=positions,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
                moe_decode_backend=moe_dec_b,
            )
        return x_pack

    @torch.no_grad()
    def generate_wavefront(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        eos_id: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Lossless `M = 4` Diagonal Space-Time Wavefront decoding with `O(1)` retro-splice rollback.

        Produces the exact same greedy token sequence as `serial_stage4` (Stage-4 `R = 8` depth)
        while advancing up to 4 diagonal stages simultaneously through `(C0, C1)`.
        """
        b, p_len = prompt_ids.shape
        if b != 1:
            raise ValueError(f"generate_wavefront requires batch_size=1, got {b}")
        device = prompt_ids.device
        if max_new_tokens <= 0:
            return torch.empty((1, 0), dtype=torch.long, device=device), {
                "tokens_emitted": 0,
                "wavefront_ticks": 0,
                "rollbacks": 0,
                "rollback_rate": 0.0,
                "stage1_accept_rate": 1.0,
                "kv_cache_bytes": 0,
            }

        n_stages = self.cfg.n_stages
        last_stage = n_stages - 1
        max_len = min(self.cfg.max_seq_len, p_len + max_new_tokens + n_stages)
        cache = self.make_cache(batch_size=1, max_seq_len=max_len, device=device)

        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")

        # 1. Full 4-stage prompt prefill (populates all 9 KV banks for 0..p_len-1)
        logits_pre, _, _ = self.forward(
            prompt_ids, cycles=n_stages, cache=cache, intra_doc_mask=False, use_flex_mask=False
        )
        assert logits_pre is not None
        tok0 = int(logits_pre[0, -1].argmax(dim=-1).item())
        verified: list[int] = [tok0]
        if max_new_tokens == 1 or (eos_id is not None and tok0 == eos_id) or p_len >= max_len:
            return torch.tensor([verified], dtype=torch.long, device=device), {
                "tokens_emitted": len(verified),
                "wavefront_ticks": 0,
                "rollbacks": 0,
                "rollback_rate": 0.0,
                "stage1_accept_rate": 1.0,
                "kv_cache_bytes": cache.persistent_bytes(),
            }

        # 2. Seed diagonal wavefront with Stage-4-verified tok0 at position p_len
        e0 = self._prelude_step(tok0, p_len, cache)
        pipe_stages: list[int] = [0]
        pipe_pos: list[int] = [p_len]
        pipe_h: list[torch.Tensor] = [e0]
        pipe_anchor: list[torch.Tensor] = [e0]
        spec_by_pos: dict[int, int] = {}

        # Last input position needed to emit the `max_new_tokens`-th generated token (`p_len + max_new_tokens - 2`)
        last_needed_in_pos = min(max_len - 1, p_len + max_new_tokens - 2)
        wavefront_ticks = 0
        n_rollbacks = 0
        n_checked = 0
        n_accepted = 0

        while len(verified) < max_new_tokens and pipe_stages:
            h_pack = torch.cat(pipe_h, dim=0)
            a_pack = torch.cat(pipe_anchor, dim=0)
            out_pack = self._wavefront_step(h_pack, a_pack, pipe_stages, pipe_pos, cache)
            wavefront_ticks += 1

            did_rollback = False
            # Oldest row is at index -1; check Stage-4 verification when it finishes `last_stage`
            if pipe_stages[-1] == last_stage:
                v_in_pos = pipe_pos[-1]
                v_tok_pos = v_in_pos + 1
                h4_out = self.coda(out_pack[-1:].unsqueeze(0), rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b)
                deep_tok = int(F.linear(h4_out, self.tok_emb.weight)[0, 0].argmax(dim=-1).item())
                verified.append(deep_tok)

                if len(verified) >= max_new_tokens or (eos_id is not None and deep_tok == eos_id):
                    cache.rewind(v_in_pos + 1)
                    break

                expected_spec = spec_by_pos.pop(v_tok_pos, None)
                if expected_spec is not None:
                    n_checked += 1
                    if deep_tok == expected_spec:
                        n_accepted += 1
                    else:
                        # Rare deep override -> O(1) zero-copy KV cursor rewind & lossless retro-splice!
                        n_rollbacks += 1
                        cache.rewind(v_in_pos + 1)
                        spec_by_pos.clear()
                        e_fix = self._prelude_step(deep_tok, v_tok_pos, cache)
                        pipe_stages = [0]
                        pipe_pos = [v_tok_pos]
                        pipe_h = [e_fix]
                        pipe_anchor = [e_fix]
                        did_rollback = True
                elif v_tok_pos <= last_needed_in_pos:
                    # Fallback if v_tok_pos was not speculated
                    cache.rewind(v_in_pos + 1)
                    e_next = self._prelude_step(deep_tok, v_tok_pos, cache)
                    pipe_stages = [0]
                    pipe_pos = [v_tok_pos]
                    pipe_h = [e_next]
                    pipe_anchor = [e_next]
                    did_rollback = True

            if did_rollback:
                continue

            # Advance all surviving rows (s < last_stage) to stage s + 1
            next_stages: list[int] = []
            next_pos: list[int] = []
            next_h: list[torch.Tensor] = []
            next_anchor: list[torch.Tensor] = []
            for r, s in enumerate(pipe_stages):
                if s < last_stage:
                    next_stages.append(s + 1)
                    next_pos.append(pipe_pos[r])
                    next_h.append(out_pack[r : r + 1])
                    next_anchor.append(pipe_anchor[r])

            # Emit Stage-1 fast draft from newest row (s == 0) if another input position is needed
            if pipe_stages[0] == 0:
                draft_tok_pos = pipe_pos[0] + 1
                if draft_tok_pos <= last_needed_in_pos:
                    h1 = out_pack[0:1].unsqueeze(0)
                    h_draft = self.coda(
                        h1 + self.draft_adapter(h1), rmsnorm_backend=rmsnorm_b, swiglu_backend=swiglu_b
                    )
                    draft_tok = int(F.linear(h_draft, self.tok_emb.weight)[0, 0].argmax(dim=-1).item())
                    spec_by_pos[draft_tok_pos] = draft_tok
                    e_new = self._prelude_step(draft_tok, draft_tok_pos, cache)
                    next_stages.insert(0, 0)
                    next_pos.insert(0, draft_tok_pos)
                    next_h.insert(0, e_new)
                    next_anchor.insert(0, e_new)

            pipe_stages, pipe_pos, pipe_h, pipe_anchor = next_stages, next_pos, next_h, next_anchor

        stats = {
            "tokens_emitted": len(verified),
            "wavefront_ticks": wavefront_ticks,
            "rollbacks": n_rollbacks,
            "rollback_rate": float(n_rollbacks / max(1, n_checked)),
            "stage1_accept_rate": float(n_accepted / max(1, n_checked)) if n_checked > 0 else 1.0,
            "kv_cache_bytes": cache.persistent_bytes(),
        }
        return torch.tensor([verified], dtype=torch.long, device=device), stats

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        decode_mode: DecodeMode = "wavefront_lossless",
        compare_options: Any = None,
    ) -> torch.Tensor:
        """Greedy decoding supporting `wavefront_lossless`, `serial_stage4`, and `stage1_only`."""
        if decode_mode not in get_args(DecodeMode):
            raise ValueError(f"Unknown decode_mode {decode_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Sidewinder36Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens <= 0:
            return torch.empty((prompt_ids.shape[0], 0), dtype=torch.long, device=prompt_ids.device)

        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        if decode_mode == "stage1_only":
            c_ans = 1

        # Use the true M=4 diagonal wavefront pipeline for B=1 full-stage greedy decoding!
        if decode_mode == "wavefront_lossless" and c_ans == self.cfg.n_stages and prompt_ids.shape[0] == 1:
            gen, _ = self.generate_wavefront(prompt_ids, max_new_tokens, eos_id=eos_id)
            return gen

        b, p_len = prompt_ids.shape
        device = prompt_ids.device
        max_len = min(self.cfg.max_seq_len, p_len + max_new_tokens)
        cache = self.make_cache(batch_size=b, max_seq_len=max_len, device=device)

        logits, _, _ = self.forward(
            prompt_ids,
            cycles=c_ans,
            cache=cache,
            decode_mode="stage1_only" if c_ans == 1 else "serial_stage4",
            intra_doc_mask=False,
            use_flex_mask=False,
        )
        assert logits is not None
        next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
        out_tokens = [next_tok]
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        if eos_id is not None:
            finished |= next_tok.squeeze(-1) == eos_id

        for _ in range(max_new_tokens - 1):
            if bool(finished.all().item()) or cache.seq_len >= max_len:
                break
            step_logits, _, _ = self.forward(
                next_tok,
                cycles=c_ans,
                cache=cache,
                decode_mode="stage1_only" if c_ans == 1 else "serial_stage4",
                intra_doc_mask=False,
                use_flex_mask=False,
            )
            assert step_logits is not None
            next_tok = step_logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            if eos_id is not None:
                finished |= next_tok.squeeze(-1) == eos_id

        return torch.cat(out_tokens, dim=1)

    @torch.no_grad()
    def routing_diagnostics(
        self,
        input_ids: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
    ) -> dict[str, float]:
        """Measure Stage-4 vs Stage-1 agreement, switch rate, and MoE load health on a validation cohort."""
        c = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        was_training = self.training
        self.eval()
        self.reset_load_stats()
        try:
            _, _, diag = self.forward_hidden(
                input_ids,
                cycles=c,
                return_diagnostics=True,
                track_load=True,
                active_mask=active_mask,
                use_flex_mask=False,
            )
            load = self.update_load_balance_biases(0.0)
        finally:
            self.train(was_training)
        assert diag is not None
        return {
            "stages": float(c),
            "burrow_last_rel_delta": float(diag["burrow_last_rel_delta"]),
            "burrow_mean_switch_rate": float(diag["burrow_mean_switch_rate"]),
            "stage1_stage4_agree": float(diag["stage1_stage4_agree"]),
            "prelude_rms": float(diag["prelude_rms"]),
            "final_stage_rms": float(diag["final_stage_rms"]),
            **{k: float(v) for k, v in load.items()},
        }
