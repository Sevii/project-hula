"""Nautilus-24M (`24.68M`) — Chambered Dual-Stack Pushdown Burrow.

Architecture:
  - Front End: Trapdoor-24M donor (`Prelude(1,024)` + shared `Sync(1,024) x 4` + `SyncAnchor` + `MemoryLatch`,
    fixed `12.0 MiB` BF16 KV cache @ `B=1, T=2,048`)
  - Chambered Dual-Stack Pushdown Automaton (`2` stacks x `D = 12` chambers x `256` dims = `12.0 KiB` BF16/token):
      1. Fixed deeper chambers + explicit FP32 pointer distribution `alpha in Delta^D`: deeper chambers
         outside `w_addr` experience ZERO interpolation and ZERO Sinkhorn mixing until uncovered by `POP`.
      2. Pointer-derived live occupancy `occ[d] = sum_{k>=d} alpha_next[k]`: popped chambers vacate immediately
         and fresh empty-chamber writes normalize to full payload (`w_eff = w_addr / occ`) with zero extra params.
      3. Top-of-Stack Burrow Core: Latch Cross-Attention + `32`-expert `d_expert=240` (`top_k=3`, `0` shared)
         Micro-MoE (`15x16` Tensor-Core aligned for `F.grouped_mm`).
      4. Pushdown Controller emitting `{PUSH, POP, REPLACE, NOOP}` per stack with checkpointed temperature
         annealing (`op_tau: 1.0 -> 0.25`); soft ops stay active through cooldown by default (`cooldown_ste_ops=False`).
  - Exit: `W_stack_exit` on final `concat(top_A, top_B)` -> `RMS(p) + 0.1 * RMS(h_sync)` -> Coda SwiGLU (1,280).
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import models.nautilus24.kernels  # noqa: F401
import models.trapdoor24.kernels  # noqa: F401
from models.mantis50.model import Mantis50Transformer
from models.mantis_turbo.model import _switch_rate, exit_boundary
from models.nautilus24.config import NAUTILUS24_ARCH, Nautilus24ModelConfig
from models.nautilus24.kernels.reference import STACK_MODE_TO_ID
from models.trapdoor24.model import (
    ConvexAnchorGate,
    Trapdoor24KVCache,
    _cached_causal_sdpa,
    intra_doc_sdpa,
    parameter_free_rms,
)
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op

StackMode = Literal["normal", "flat_register", "fifo_corrupt", "max_depth_2"]


class DualStackPushdownController(nn.Module):
    """Differentiable O(D) Chambered Dual-Stack Pushdown Automaton with occupancy-corrected writes."""

    def __init__(self, cfg: Nautilus24ModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_stacks = int(cfg.n_stacks)
        self.d_stack = int(cfg.d_stack)
        self.stack_depth = int(cfg.stack_depth)
        self.ctrl_hidden = int(cfg.stack_ctrl_hidden)
        self.eps = float(cfg.rmsnorm_eps)
        self.ste_ops = bool(cfg.ste_ops)

        d, ds, ns, h = self.d_model, self.d_stack, self.n_stacks, self.ctrl_hidden

        # 1. Stack Seeder (seeds chamber 0 of Stacks A & B)
        self.w_seed = nn.Linear(d, ds, bias=False)
        self.stack_id_bias = nn.Parameter(torch.empty(ns, ds))

        # 2. Top-of-Stack Query Bridge (reuses donor ConvexAnchorGate from burrow_core.anchor!)
        self.w_top_proj = nn.Linear(d, d, bias=False)
        self.top_anchor = ConvexAnchorGate(d, cfg.anchor_bottleneck, cfg.init_sync_anchor_bias, self.eps)

        # 3. Pushdown Controller ({PUSH, POP, REPLACE, NOOP} per stack + payload projector)
        self.w_op_down = nn.Linear(2 * d, h, bias=False)
        self.w_op_up = nn.Linear(h, ns * 4, bias=True)
        self.w_push_val = nn.Linear(d, d, bias=False)

        # 4. Stack Exit Readout
        self.w_stack_exit = nn.Linear(d, d, bias=False)

        # Persistent op temperature & STE buffers (updated during training; preserved across save/resume)
        self.register_buffer("op_tau", torch.tensor(float(cfg.op_tau_start), dtype=torch.float32))
        self.register_buffer("ste_ops_active", torch.tensor(bool(cfg.ste_ops), dtype=torch.bool))

        self.reset_parameters(cfg.init_std, cfg.residual_init_std)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self.ste_ops = bool(self.ste_ops_active.item())

    def set_ste_ops(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.ste_ops = flag
        with torch.no_grad():
            self.ste_ops_active.fill_(flag)

    @staticmethod
    def live_occupancy(alpha: torch.Tensor) -> torch.Tensor:
        """Exact live chamber occupancy `P(ptr >= d) = sum_{k>=d} alpha[..., k]` in FP32."""
        return torch.flip(torch.cumsum(torch.flip(alpha.float(), dims=(-1,)), dim=-1), dims=(-1,))

    def reset_parameters(self, init_std: float, resid_std: float) -> None:
        nn.init.normal_(self.w_seed.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.stack_id_bias, mean=0.0, std=init_std)
        nn.init.normal_(self.w_top_proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_op_down.weight, mean=0.0, std=init_std)
        # Small non-zero init preserves REPLACE/NOOP prior while giving immediate step-0 grad to w_op_down!
        nn.init.normal_(self.w_op_up.weight, mean=0.0, std=0.005)
        nn.init.normal_(self.w_push_val.weight, mean=0.0, std=resid_std)
        nn.init.normal_(self.w_stack_exit.weight, mean=0.0, std=resid_std)
        with torch.no_grad():
            per_stack_bias = torch.tensor([0.0, 0.0, 1.2, 0.5], dtype=torch.float32)
            self.w_op_up.bias.copy_(per_stack_bias.repeat(self.n_stacks))

    def init_state(
        self, h_sync: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(chambers [B,T,S,D,d_s], alpha [B,T,S,D] FP32)` with BF16 chambers under autocast."""
        b, t, _ = h_sync.shape
        ns, depth, ds = self.n_stacks, self.stack_depth, self.d_stack
        s0_proj = self.w_seed(h_sync)
        chamber_dtype = s0_proj.dtype
        s0 = s0_proj.unsqueeze(2) + self.stack_id_bias.to(chamber_dtype).view(1, 1, ns, ds)
        zeros_rest = torch.zeros((b, t, ns, depth - 1, ds), dtype=chamber_dtype, device=h_sync.device)
        chambers = torch.cat((s0.unsqueeze(3), zeros_rest), dim=3)  # [B, T, S, D, ds]

        alpha = torch.zeros((b, t, ns, depth), dtype=torch.float32, device=h_sync.device)
        alpha[..., 0] = 1.0
        return chambers, alpha

    def read_top(
        self, chambers: torch.Tensor, alpha: torch.Tensor, *, read_top_backend: str = "torch"
    ) -> torch.Tensor:
        """Read Top-of-Stack `[B, T, d_model]` in strict FP32 via pointer distribution `alpha`."""
        read_fn = get_op("nautilus_stack_read_top", read_top_backend)  # type: ignore[arg-type]
        return read_fn(chambers, alpha)

    def _run_anchor(
        self,
        anchor_mod: ConvexAnchorGate,
        h: torch.Tensor,
        anchor: torch.Tensor,
        *,
        dual_rms_cat_backend: str = "torch",
        convex_anchor_backend: str = "torch",
    ) -> torch.Tensor:
        if dual_rms_cat_backend == "torch" and convex_anchor_backend == "torch":
            out, _ = anchor_mod(h, anchor)
            return out
        dual_fn = get_op("nautilus_dual_rms_cat", dual_rms_cat_backend)  # type: ignore[arg-type]
        blend_fn = get_op("nautilus_convex_anchor_blend", convex_anchor_backend)  # type: ignore[arg-type]
        gate_in = dual_fn(h, anchor, anchor_mod.rmsnorm_eps, out_dtype=h.dtype)
        g_logits = anchor_mod.w_up(F.silu(anchor_mod.w_down(gate_in)))
        return blend_fn(h, anchor, g_logits)

    def query_from_top(
        self,
        top_fp32: torch.Tensor,
        h_sync: torch.Tensor,
        *,
        rms_free_backend: str = "torch",
        dual_rms_cat_backend: str = "torch",
        convex_anchor_backend: str = "torch",
    ) -> torch.Tensor:
        rms_fn = get_op("nautilus_rms_free", rms_free_backend)  # type: ignore[arg-type]
        h_proj = self.w_top_proj(rms_fn(top_fp32, self.eps, out_dtype=h_sync.dtype))
        return self._run_anchor(
            self.top_anchor,
            h_proj,
            h_sync,
            dual_rms_cat_backend=dual_rms_cat_backend,
            convex_anchor_backend=convex_anchor_backend,
        )

    def update_stacks(
        self,
        chambers: torch.Tensor,
        alpha: torch.Tensor,
        top_fp32: torch.Tensor,
        u_moe: torch.Tensor,
        *,
        stack_mode: StackMode,
        ste_ops: bool | None = None,
        dual_rms_cat_backend: str = "torch",
        stack_update_backend: str = "torch",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply differentiable O(D) chambered pushdown op and return `(chambers, alpha, probs)`."""
        b, t, ns, _depth, ds = chambers.shape
        use_ste = self.ste_ops if ste_ops is None else bool(ste_ops)

        # Compute payload under active autocast (BF16 Tensor Cores on CUDA, FP32 outside autocast)
        v_new_proj = self.w_push_val(u_moe).view(b, t, ns, ds)

        dual_fn = get_op("nautilus_dual_rms_cat", dual_rms_cat_backend)  # type: ignore[arg-type]
        ctrl_in = dual_fn(u_moe, top_fp32, self.eps, out_dtype=torch.float32)

        with torch.autocast(device_type=u_moe.device.type, enabled=False):
            hidden = F.silu(F.linear(ctrl_in, self.w_op_down.weight.float()))
            logits = F.linear(hidden, self.w_op_up.weight.float(), self.w_op_up.bias.float()).view(b, t, ns, 4)

        upd_fn = get_op("nautilus_stack_update", stack_update_backend)  # type: ignore[arg-type]
        return upd_fn(
            chambers,
            alpha,
            logits,
            v_new_proj,
            self.op_tau,
            mode_id=STACK_MODE_TO_ID[stack_mode],
            use_ste=use_ste,
        )

    def exit_readout(
        self, chambers: torch.Tensor, alpha: torch.Tensor, *, read_top_backend: str = "torch"
    ) -> torch.Tensor:
        top = self.read_top(chambers, alpha, read_top_backend=read_top_backend).to(self.w_stack_exit.weight.dtype)
        return self.w_stack_exit(top)


class Nautilus24Transformer(Mantis50Transformer):
    """Nautilus-24M (`24,681,352` params) — Chambered Dual-Stack Pushdown Burrow."""

    ARCH = NAUTILUS24_ARCH
    prefix_cycles = 0

    def __init__(self, cfg: Nautilus24ModelConfig, kernels: KernelConfig | None = None) -> None:
        super().__init__(cfg, kernels)
        assert self.base.burrow_core is not None
        # `mode="ctrl_single_lane"` leaves one unused single-lane anchor on burrow_core; remove it & CompareLanes.
        self.base.burrow_core.anchor = None
        self.compare = None  # type: ignore[assignment]
        self.stacks = DualStackPushdownController(cfg)

    def set_op_tau(self, tau: float) -> None:
        with torch.no_grad():
            self.stacks.op_tau.fill_(float(tau))

    def set_ste_ops(self, enabled: bool) -> None:
        self.stacks.set_ste_ops(enabled)

    def on_train_step_start(self, *, seen: int, total_tokens: int, stable_end_tokens: int) -> None:
        """Linearly anneal `op_tau_start -> op_tau_end` over `0 -> stable_end_tokens` and enable cooldown STE."""
        del total_tokens
        end = max(1, int(stable_end_tokens))
        frac = min(1.0, max(0.0, float(seen) / float(end)))
        tau = float(self.cfg.op_tau_start) + frac * (float(self.cfg.op_tau_end) - float(self.cfg.op_tau_start))
        self.set_op_tau(tau)
        ste_active = bool(self.cfg.ste_ops) or (bool(self.cfg.cooldown_ste_ops) and int(seen) >= end)
        self.set_ste_ops(ste_active)

    def _moe_weight_cache(self, device: torch.device, *, n_tokens: int, cycles: int):
        assert self.base.burrow_core is not None
        if cycles <= 0 or n_tokens <= 1 or not (device.type == "cuda" and hasattr(F, "grouped_mm")):
            return nullcontext()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else next(self.parameters()).dtype
        )
        return self.base.burrow_core.moe.grouped_weight_cache(mm_dtype, fuse_gate_up=True)

    def param_groups(
        self,
        weight_decay: float,
        *,
        use_muon: bool = False,
        muon_weight_decay: float = 0.05,
        core_lr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Disjoint Muon/AdamW groups: Trapdoor24 trunk/MoE + Stack linear maps -> Muon; op controller/anchors -> AdamW."""
        groups = self.base.param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )

        st = self.stacks
        muon_front: list[nn.Parameter] = [st.w_seed.weight, st.w_stack_exit.weight]
        muon_core: list[nn.Parameter] = [st.w_top_proj.weight, st.w_push_val.weight]
        adam_decay: list[nn.Parameter] = [
            st.top_anchor.w_down.weight,
            st.top_anchor.w_up.weight,
            st.w_op_down.weight,
            st.w_op_up.weight,
        ]
        adam_nodecay: list[nn.Parameter] = [
            st.stack_id_bias,
            st.top_anchor.w_up.bias,
            st.w_op_up.bias,
        ]

        if use_muon:
            groups.append({"params": muon_front, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": 1.0})
            groups.append(
                {"params": muon_core, "use_muon": True, "weight_decay": muon_weight_decay, "lr_mult": core_lr_mult}
            )
        else:
            adam_decay.extend(muon_front)
            adam_decay.extend(muon_core)
        groups.append({"params": adam_decay, "use_muon": False, "weight_decay": weight_decay, "lr_mult": 1.0})
        groups.append({"params": adam_nodecay, "use_muon": False, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        stack_mode: StackMode = "normal",
        ste_ops: bool | None = None,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        """Forward pass returning `(final_hidden, None, diagnostics)` (or `(None, None, None)` if `prefix_only`)."""
        if stack_mode not in get_args(StackMode):
            raise ValueError(f"Unknown stack_mode {stack_mode!r}")
        if compare_options is not None:
            raise ValueError(f"Nautilus24Transformer does not support compare_options={compare_options!r}")

        b, t = input_ids.shape
        diag_mask: torch.Tensor | None = None
        if active_mask is not None:
            diag_mask = active_mask.to(device=input_ids.device, dtype=torch.bool)
            if diag_mask.shape != (b, t):
                raise ValueError(f"Expected active_mask shape {(b, t)}, got {tuple(diag_mask.shape)}")
            if not diag_mask.any():
                diag_mask = None
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)

        if c_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={c_req} or end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if prefix_only and (cache is None or c_req != 0):
            raise ValueError("prefix_only=True requires a KV cache and cycles=0")
        if cache is not None:
            self._validate_cache(cache, b, c_req)

        m = self.base
        assert m.prelude is not None and m.sync_core is not None and m.sync_anchor is not None
        assert m.latch is not None and m.burrow_core is not None and m.coda is not None

        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        read_top_b = self.kernels.backend_for("nautilus_stack_read_top")
        stack_upd_b = self.kernels.backend_for("nautilus_stack_update")
        moe_dec_b = self.kernels.backend_for("nautilus_moe_decode")
        qnorm_rope_b = self.kernels.backend_for("nautilus_qnorm_partial_rope_pack")
        dual_rms_b = self.kernels.backend_for("nautilus_dual_rms_cat")
        anchor_b = self.kernels.backend_for("nautilus_convex_anchor_blend")
        rms_free_b = self.kernels.backend_for("nautilus_rms_free")
        bc = m.burrow_core

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        # 1. Prelude + 2. Shared Sync x 4 + SyncAnchor
        e = m.prelude(
            m.tok_emb(input_ids),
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
        h_sync = e
        for r in range(self.cfg.r_sync):
            if r > 0:
                h_sync = self.stacks._run_anchor(
                    m.sync_anchor,
                    h_sync,
                    e,
                    dual_rms_cat_backend=dual_rms_b,
                    convex_anchor_backend=anchor_b,
                )
            h_sync = self._sync_block(r)(
                h_sync,
                cos,
                sin,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
                block_mask=block_mask,
                dense_mask=dense_mask,
                cache=cache,
                bank_idx=1 + r,
                start_pos=start_pos,
            )

        # 3. Causal Memory Latch (fixed 12.0 MiB BF16 KV @ B=1, T=2048)
        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        if prefix_only:
            return None, None, None

        # 4. Initialize Dual-Stack Pushdown Chambers and execute `c_req` pushdown cycles
        chambers, ptr_alpha = self.stacks.init_state(h_sync)
        use_ckpt = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()

        first_idx: torch.Tensor | None = None
        prev_idx: torch.Tensor | None = None
        switch_rates: list[float] = []
        rel_deltas: list[float] = []
        op_probs_sum = torch.zeros(4, dtype=torch.float32, device=input_ids.device)
        depth_means: list[float] = []
        d_idx = (
            torch.arange(self.cfg.stack_depth, dtype=torch.float32, device=ptr_alpha.device)
            if return_diagnostics
            else None
        )

        with self._moe_weight_cache(input_ids.device, n_tokens=b * t, cycles=c_req):
            for cyc in range(c_req):
                prev_top = (
                    self.stacks.read_top(chambers, ptr_alpha, read_top_backend=read_top_b)
                    if return_diagnostics
                    else None
                )
                frozen_for_step = first_idx if (freeze_burrow1_routing and cyc > 0) else None

                def _run_step(ch, al, hs, km, vm, frozen):
                    top_f = self.stacks.read_top(ch, al, read_top_backend=read_top_b)
                    h_q = self.stacks.query_from_top(
                        top_f,
                        hs,
                        rms_free_backend=rms_free_b,
                        dual_rms_cat_backend=dual_rms_b,
                        convex_anchor_backend=anchor_b,
                    )
                    if qnorm_rope_b != "torch":
                        z_a = bc.attn_norm(h_q, rmsnorm_b)
                        q_proj = bc.wq(z_a).view(b, t, bc.n_q_heads, bc.head_dim)
                        qnorm_fn = get_op("nautilus_qnorm_partial_rope_pack", qnorm_rope_b)  # type: ignore[arg-type]
                        q = qnorm_fn(q_proj, bc.q_norm.weight, cos, sin, bc.rotary_dim, eps=bc.q_norm.eps)
                        if cache is not None:
                            attn_out = _cached_causal_sdpa(q, km, vm, start_pos, dense_mask=dense_mask)
                        else:
                            attn_out = intra_doc_sdpa(
                                q, km, vm, block_mask=block_mask, dense_mask=dense_mask, is_causal=True
                            )
                        d_attn = bc.wo(attn_out.transpose(1, 2).contiguous().view(b, t, bc.n_q_heads * bc.head_dim))
                    else:
                        d_attn = bc._cross_attn(
                            h_q,
                            km,
                            vm,
                            cos,
                            sin,
                            rmsnorm_backend=rmsnorm_b,
                            block_mask=block_mask,
                            dense_mask=dense_mask,
                            is_cached=cache is not None,
                            start_pos=start_pos,
                        )
                    h_mid = h_q + d_attn
                    z_m = bc.mlp_norm(h_mid, rmsnorm_b)
                    # Routed-only MoE dispatch (n_shared_experts=0, d_expert=240 TC-aligned grouped_mm / fused decode)
                    rms_fn = get_op("nautilus_rms_free", rms_free_b)  # type: ignore[arg-type]
                    delta_moe = rms_fn(h_mid - hs, self.cfg.rmsnorm_eps)
                    ix, w_moe = bc.moe.route(torch.cat((z_m, delta_moe), dim=-1), frozen)
                    z_flat = z_m.reshape(b * t, self.cfg.d_model)
                    ix_flat = ix.reshape(b * t, bc.moe.top_k)
                    w_flat = w_moe.reshape(b * t, bc.moe.top_k)
                    if moe_dec_b != "torch" and b * t <= 8 and not torch.is_grad_enabled():
                        dec_fn = get_op("nautilus_moe_decode", moe_dec_b)  # type: ignore[arg-type]
                        d_moe = dec_fn(
                            z_flat, ix_flat, w_flat, bc.moe.w_gate, bc.moe.w_up, bc.moe.w_down
                        ).view(b, t, self.cfg.d_model)
                    else:
                        d_moe = bc.moe._dispatch_routed(z_flat, ix_flat, w_flat, swiglu_b).view(
                            b, t, self.cfg.d_model
                        )
                    u_moe = h_mid + d_moe
                    ch_n, al_n, pr = self.stacks.update_stacks(
                        ch,
                        al,
                        top_f,
                        u_moe,
                        stack_mode=stack_mode,
                        ste_ops=ste_ops,
                        dual_rms_cat_backend=dual_rms_b,
                        stack_update_backend=stack_upd_b,
                    )
                    return ch_n, al_n, ix, pr

                if use_ckpt and not return_diagnostics:
                    chambers, ptr_alpha, idx, probs = checkpoint(
                        _run_step,
                        chambers,
                        ptr_alpha,
                        h_sync,
                        k_mem_full,
                        v_mem_full,
                        frozen_for_step,
                        use_reentrant=False,
                    )
                else:
                    chambers, ptr_alpha, idx, probs = _run_step(
                        chambers, ptr_alpha, h_sync, k_mem_full, v_mem_full, frozen_for_step
                    )

                if track_load:
                    bc.moe.record_load(idx, active_mask)
                if cyc == 0:
                    first_idx = idx.detach()
                if return_diagnostics:
                    with torch.no_grad():
                        if prev_idx is not None:
                            switch_rates.append(_switch_rate(prev_idx, idx, active_mask))
                        prev_idx = idx.detach()
                        probs_d = probs.detach()
                        alpha_d = ptr_alpha.detach()
                        if diag_mask is not None:
                            probs_act = probs_d[diag_mask]  # [N_act, S, 4]
                            alpha_act = alpha_d[diag_mask]  # [N_act, S, D]
                        else:
                            probs_act = probs_d.reshape(-1, self.cfg.n_stacks, 4)
                            alpha_act = alpha_d.reshape(-1, self.cfg.n_stacks, self.cfg.stack_depth)
                        op_probs_sum += probs_act.mean(dim=(0, 1))
                        assert d_idx is not None
                        depth_means.append(float((alpha_act * d_idx).sum(dim=-1).mean().item()))
                        if prev_top is not None:
                            cur_top = self.stacks.read_top(chambers, ptr_alpha)
                            cur_f = cur_top[diag_mask] if diag_mask is not None else cur_top
                            prev_f = prev_top[diag_mask] if diag_mask is not None else prev_top
                            delta_rms = (cur_f - prev_f).pow(2).mean().sqrt()
                            cur_rms = cur_f.pow(2).mean().sqrt().clamp_min(1e-6)
                            rel_deltas.append(float((delta_rms / cur_rms).item()))

        # 5. Stack Exit Readout + Normalized Exit Boundary + Token-Wise Coda SwiGLU
        coda = m.coda
        pooled = self.stacks.exit_readout(chambers, ptr_alpha, read_top_backend=read_top_b)
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        h_out = m.final_norm(h_coda, rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            with torch.no_grad():
                top_final = self.stacks.read_top(chambers, ptr_alpha).view(b, t, self.cfg.n_stacks, self.cfg.d_stack)
                hs_full = h_sync.detach().float()
                pl_full = pooled.detach().float()
                al_full = ptr_alpha.detach()
                if diag_mask is not None:
                    tf = top_final[diag_mask]  # [N_act, S, ds]
                    hs_act = hs_full[diag_mask]
                    pl_act = pl_full[diag_mask]
                    al_act = al_full[diag_mask]
                else:
                    tf = top_final.reshape(-1, self.cfg.n_stacks, self.cfg.d_stack)
                    hs_act = hs_full.reshape(-1, self.cfg.d_model)
                    pl_act = pl_full.reshape(-1, self.cfg.d_model)
                    al_act = al_full.reshape(-1, self.cfg.n_stacks, self.cfg.stack_depth)
                s_rms = tf.pow(2).mean(dim=-1).sqrt().mean(dim=0)
                snorm = F.normalize(tf, dim=-1)
                gram = torch.einsum("nid,njd->nij", snorm, snorm).mean(dim=0)
                off_mask = ~torch.eye(self.cfg.n_stacks, dtype=torch.bool, device=gram.device)
                op_avg = (op_probs_sum / max(1, c_req)).tolist()
                al_clamped = al_act.clamp_min(1e-12)
                ptr_ent = float(-(al_clamped * al_clamped.log()).sum(dim=-1).mean().item())
                eff_ste = self.stacks.ste_ops if ste_ops is None else bool(ste_ops)
                diag = {
                    "r_sync": self.cfg.r_sync,
                    "cycles": c_req,
                    "stack_mode": stack_mode,
                    "op_tau": float(self.stacks.op_tau.item()),
                    "ste_ops": bool(eff_ste),
                    "burrow_last_rel_delta": rel_deltas[-1] if rel_deltas else 0.0,
                    "burrow_mean_switch_rate": sum(switch_rates) / max(1, len(switch_rates)) if switch_rates else 0.0,
                    "lane_mean_offdiag_cos": float(gram[off_mask].mean().item()) if off_mask.any() else 0.0,
                    "lane_rms_min": float(s_rms.min().item()),
                    "lane_rms_max": float(s_rms.max().item()),
                    "stack_mean_depth": sum(depth_means) / max(1, len(depth_means)) if depth_means else 0.0,
                    "stack_max_mean_depth": max(depth_means) if depth_means else 0.0,
                    "stack_ptr_entropy": ptr_ent,
                    "op_prob_push": op_avg[0],
                    "op_prob_pop": op_avg[1],
                    "op_prob_replace": op_avg[2],
                    "op_prob_noop": op_avg[3],
                    "h_sync_rms": float(hs_act.pow(2).mean().sqrt().item()),
                    "pooled_rms": float(pl_act.pow(2).mean().sqrt().item()),
                }

        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        stack_mode: StackMode = "normal",
        ste_ops: bool | None = None,
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        h_out, _, diag = self.forward_hidden(
            input_ids,
            cycles=cycles,
            cache=cache,
            prefix_only=prefix_only,
            stack_mode=stack_mode,
            ste_ops=ste_ops,
            normalize=normalize,
            alpha=alpha,
            return_diagnostics=return_diagnostics,
            freeze_burrow1_routing=freeze_burrow1_routing,
            compare_options=compare_options,
            track_load=track_load,
            active_mask=active_mask,
            intra_doc_mask=intra_doc_mask,
            use_flex_mask=use_flex_mask,
        )
        if h_out is None:
            return None, None, diag
        logits = F.linear(h_out, self.tok_emb.weight)
        loss: torch.Tensor | None = None
        if targets is not None:
            ce_fn = get_op("cross_entropy", self.kernels.backend_for("cross_entropy"))  # type: ignore[arg-type]
            loss = ce_fn(h_out, self.tok_emb.weight, targets)
        return logits, loss, diag

    @torch.no_grad()
    def routing_diagnostics(self, ids: torch.Tensor, active_mask: torch.Tensor) -> dict[str, Any]:
        _, _, stats = self.forward_hidden(
            ids,
            cycles=self.cfg.default_eval_cycles,
            active_mask=active_mask,
            return_diagnostics=True,
            use_flex_mask=False,
        )
        assert stats is not None
        return {
            k: stats[k]
            for k in (
                "burrow_mean_switch_rate",
                "op_tau",
                "ste_ops",
                "stack_mean_depth",
                "stack_max_mean_depth",
                "stack_ptr_entropy",
                "op_prob_push",
                "op_prob_pop",
                "op_prob_replace",
                "op_prob_noop",
                "burrow_last_rel_delta",
            )
            if k in stats
        }

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        stack_mode: StackMode = "normal",
        ste_ops: bool | None = None,
        compare_options: Any = None,
    ) -> torch.Tensor:
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if compare_options is not None:
            raise ValueError(f"Nautilus24Transformer does not support compare_options={compare_options!r}")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]

        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        c_ans = self.cfg.default_eval_cycles if cycles_answer is None else int(cycles_answer)
        cache = self.make_cache(batch_size=b, max_seq_len=p_len + max_new_tokens + 1, dtype=cache_dtype, device=device)

        step_kw = {"stack_mode": stack_mode, "ste_ops": ste_ops}
        stop_id = self.cfg.eos_id if eos_id is None else int(eos_id)
        out_tokens: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if p_len > 1:
                self.forward(prompt_ids[:, :-1], cycles=0, cache=cache, prefix_only=True)
            logits, _, _ = self.forward(prompt_ids[:, -1:], cycles=c_ans, cache=cache, **step_kw)
            assert logits is not None
            next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
            out_tokens.append(next_tok)
            if not (b == 1 and int(next_tok.item()) == stop_id):
                for _ in range(max_new_tokens - 1):
                    logits, _, _ = self.forward(next_tok, cycles=c_ans, cache=cache, **step_kw)
                    assert logits is not None
                    next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
                    out_tokens.append(next_tok)
                    if b == 1 and int(next_tok.item()) == stop_id:
                        break
        return torch.cat(out_tokens, dim=1)
