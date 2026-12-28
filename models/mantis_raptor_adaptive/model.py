"""Mantis-Raptor-Adaptive: cycle-6 3-class early-exit controller with batched compaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, get_args

import torch
from torch import nn
from torch.nn import functional as F

from models.mantis_raptor.model import MantisRaptorTransformer
from models.mantis_raptor_adaptive.config import (
    RAPTOR_ADAPTIVE_ARCH,
    MantisRaptorAdaptiveModelConfig,
)
from models.mantis_turbo.model import exit_boundary
from models.trapdoor24.model import Trapdoor24KVCache, parameter_free_rms
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op

AdaptiveMode = Literal[
    "auto", "decide_once", "force_shallow", "force_deep", "force_deep_with_sync", "random"
]
ADAPTIVE_MODES: tuple[AdaptiveMode, ...] = get_args(AdaptiveMode)


class AdaptiveDepthController(nn.Module):
    """Lightweight head mapping cycle-6 pooled state + 9 static/dynamical features to exit value."""

    def __init__(self, cfg: MantisRaptorAdaptiveModelConfig):
        super().__init__()
        self.controller_type = cfg.controller_type
        in_d = cfg.controller_in_dim
        if self.controller_type == "scalar":
            self.head: nn.Module = nn.Linear(in_d, 1)
        elif self.controller_type == "linear":
            self.head = nn.Linear(in_d, 3)
        else:
            self.head = nn.Sequential(
                nn.Linear(in_d, cfg.controller_hidden),
                nn.SiLU(),
                nn.Linear(cfg.controller_hidden, 3),
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features.float())

    def score_benefit(self, logits: torch.Tensor, risk_lambda: float = 1.0) -> torch.Tensor:
        if self.controller_type == "scalar":
            return logits.squeeze(-1)
        probs = F.softmax(logits.float(), dim=-1)
        # Class order: 0 = spoiled (-1), 1 = tie (0), 2 = corrected (+1).
        return probs[..., 2] - float(risk_lambda) * probs[..., 0]


def compute_cycle6_features(
    lanes_prev: torch.Tensor,
    lanes_cur: torch.Tensor,
    p_prev: torch.Tensor,
    p_cur: torch.Tensor,
    alpha: torch.Tensor,
    h_sync: torch.Tensor,
    a_ids_prev: torch.Tensor,
    a_ids_cur: torch.Tensor,
    b_ids_prev: torch.Tensor,
    b_ids_cur: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute the 521-dim FP32 controller input: `RMS(p_6)` + 4 static + 5 dynamical `5->6` features."""
    l6 = lanes_cur.float()
    l5 = lanes_prev.float()
    p6 = p_cur.float()
    p5 = p_prev.float()
    hs = h_sync.float()
    w = alpha.float()

    # 4 static lane features at cycle 6
    r_sq = l6.square().mean(dim=-1) + eps  # [B, T, 4]
    r = r_sq.sqrt()
    r_bar = r.mean(dim=-1).clamp_min(eps)  # [B, T]
    scale = r_bar.log()
    spread = (r.amax(dim=-1) - r.amin(dim=-1)) / r_bar
    concentration = w.square().sum(dim=-1)
    weighted_energy = (w * r_sq).sum(dim=-1).clamp_min(eps)
    disagreement = 1.0 - (p6.square().mean(dim=-1) + eps) / weighted_energy

    # 5 zero-exit-cost dynamical 5 -> 6 features
    diff_norm = (l6 - l5).square().sum(dim=(-2, -1)).sqrt()
    cur_norm = l6.square().sum(dim=(-2, -1)).sqrt().clamp_min(eps)
    lane_movement = diff_norm / cur_norm
    pool_cos = F.cosine_similarity(p6, p5, dim=-1, eps=eps)
    anchor_cos = F.cosine_similarity(p6, hs, dim=-1, eps=eps)
    a_switched = (
        a_ids_cur.sort(dim=-1).values != a_ids_prev.sort(dim=-1).values
    ).any(dim=-1).float()
    b_switched = (
        b_ids_cur.sort(dim=-1).values != b_ids_prev.sort(dim=-1).values
    ).any(dim=-1).float()

    scalars = torch.stack(
        (
            scale,
            spread,
            concentration,
            disagreement,
            lane_movement,
            pool_cos,
            anchor_cos,
            a_switched,
            b_switched,
        ),
        dim=-1,
    )
    p6_norm = parameter_free_rms(p6, eps)
    return torch.cat((p6_norm, scalars), dim=-1)


class MantisRaptorAdaptiveTransformer(MantisRaptorTransformer):
    ARCH = RAPTOR_ADAPTIVE_ARCH

    def __init__(
        self,
        cfg: MantisRaptorAdaptiveModelConfig,
        kernels: KernelConfig | None = None,
    ):
        super().__init__(cfg, kernels)
        self.controller = AdaptiveDepthController(cfg)

    def freeze_backbone(self) -> None:
        for name, param in self.named_parameters():
            param.requires_grad_(name.startswith("controller."))

    def _pool_lanes_with_weights(
        self, lanes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coda = self.base.coda
        normed = parameter_free_rms(lanes, self.cfg.rmsnorm_eps).float()
        scores = torch.einsum("btkd,kd->btk", normed, coda.w_ro.float()) + coda.b_ro.float()
        w_out = F.softmax(scores, dim=-1)
        pooled = (lanes.float() * w_out.unsqueeze(-1)).sum(dim=-2).to(lanes.dtype)
        return pooled, w_out

    def _run_exit(
        self,
        pooled: torch.Tensor,
        h_sync: torch.Tensor,
        *,
        normalize: bool | None,
        alpha: float | None,
    ) -> torch.Tensor:
        m = self.base
        coda = m.coda
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(
            pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps
        )
        z = coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_coda = x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z)))
        return m.final_norm(h_coda, rmsnorm_b)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | None = None,
        prefix_only: bool = False,
        gear: str = "compare",
        normalize: bool | None = None,
        alpha: float | None = None,
        return_diagnostics: bool = False,
        collapse_lanes: bool = False,
        freeze_burrow1_routing: bool = False,
        compare_options: Any = None,
        track_load: bool = False,
        active_mask: torch.Tensor | None = None,
        intra_doc_mask: bool | None = None,
        use_flex_mask: bool = True,
        adaptive_mode: AdaptiveMode | None = None,
        threshold: float | None = None,
        risk_lambda: float | None = None,
        random_continue_prob: float = 0.5,
        random_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        # Fixed-depth or prefix-only calls delegate directly to standard Raptor.
        use_adaptive = (
            (not prefix_only)
            and (adaptive_mode is not None or (cycles is None and self.cfg.adaptive_enabled))
        )
        if not use_adaptive:
            return super().forward_hidden(
                input_ids,
                cycles=cycles,
                cache=cache,
                prefix_only=prefix_only,
                gear=gear,
                normalize=normalize,
                alpha=alpha,
                return_diagnostics=return_diagnostics,
                collapse_lanes=collapse_lanes,
                freeze_burrow1_routing=freeze_burrow1_routing,
                compare_options=compare_options,
                track_load=track_load,
                active_mask=active_mask,
                intra_doc_mask=intra_doc_mask,
                use_flex_mask=use_flex_mask,
            )

        mode: AdaptiveMode = "auto" if adaptive_mode is None else adaptive_mode
        if mode not in ADAPTIVE_MODES:
            raise ValueError(f"Unknown adaptive_mode={mode!r}; expected {ADAPTIVE_MODES}")

        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        c_shallow = int(self.cfg.shallow_cycles)
        c_deep = int(self.cfg.deep_cycles)

        if end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid end_pos={end_pos} (max_seq_len={self.cfg.max_seq_len})")
        if cache is not None:
            self._validate_cache(cache, b, c_deep)

        m = self.base
        cos = m.rope_cos[:, :, start_pos:end_pos, :]
        sin = m.rope_sin[:, :, start_pos:end_pos, :]
        rmsnorm_b = self.kernels.backend_for("rmsnorm")
        swiglu_b = self.kernels.backend_for("swiglu")
        sinkhorn_b = self.kernels.backend_for("trapdoor_sinkhorn")
        mhc_sc_b = self.kernels.backend_for("trapdoor_mhc_scatter_combine")
        mhc_mw_b = self.kernels.backend_for("trapdoor_mhc_mix_writeback")
        moe_dec_b = self.kernels.backend_for("trapdoor_moe_decode")
        cmp_prep_b = self.kernels.backend_for("mantis_compare_prep")
        cmp_wb_b = self.kernels.backend_for("mantis_compare_writeback")
        cmp_dec_b = self.kernels.backend_for("mantis_compare_decode")

        use_intra = self.cfg.intra_doc_mask if intra_doc_mask is None else bool(intra_doc_mask)
        block_mask = None
        dense_mask = None
        if cache is None and use_intra:
            doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        # 1. Front end + 2. Sync + 3. Causal Memory Latch (populated once regardless of exit depth)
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
                h_sync, _ = m.sync_anchor(h_sync, e)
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

        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if cache is not None:
            k_mem_full, v_mem_full = cache.update(cache.latch_bank_idx, k_mem, v_mem, start_pos)
            cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        lanes = h_sync.unsqueeze(-2) + m.burrow_core.p_lane.to(h_sync.dtype).view(
            1, 1, self.cfg.k_lanes, -1
        )

        def _one_cycle(
            st, hs, km, vm, cyc, first_a, first_b, b_mask, d_mask
        ):
            frozen_a = first_a if (freeze_burrow1_routing and cyc > 1) else None
            st, a_ids, _ = m.burrow_core.step_mhc(
                st,
                hs,
                km,
                vm,
                cos,
                sin,
                rmsnorm_backend=rmsnorm_b,
                swiglu_backend=swiglu_b,
                sinkhorn_backend=sinkhorn_b,
                mhc_scatter_backend=mhc_sc_b,
                mhc_mix_backend=mhc_mw_b,
                moe_decode_backend=moe_dec_b,
                block_mask=b_mask,
                dense_mask=d_mask,
                is_cached=cache is not None,
                start_pos=start_pos,
                collapse_lanes=collapse_lanes,
                frozen_idx=frozen_a,
                track_load=False,
            )
            if track_load:
                m.burrow_core.moe.record_load(a_ids, active_mask)
            st, _, b_ids = self.compare.step(
                st,
                cycle=cyc,
                first_ids=first_b,
                options=compare_options,
                track_load=track_load,
                active_mask=active_mask,
                checkpointed=False,
                mode=gear,
                swiglu_backend=swiglu_b,
                prep_backend=cmp_prep_b,
                writeback_backend=cmp_wb_b,
                decode_backend=cmp_dec_b,
                return_stats=False,
            )
            return st, a_ids, b_ids

        first_a = first_b = None
        lanes_prev = a_prev = b_prev = None
        a_cur = b_cur = None

        with self._moe_weight_cache(input_ids.device):
            for cyc in range(1, c_shallow + 1):
                lanes, a_cur, b_cur = _one_cycle(
                    lanes, h_sync, k_mem_full, v_mem_full, cyc, first_a, first_b, block_mask, dense_mask
                )
                if cyc == 1:
                    first_a = a_cur.detach()
                    first_b = None if b_cur is None else b_cur.detach()
                if cyc == c_shallow - 1:
                    lanes_prev = lanes
                    a_prev = a_cur
                    b_prev = b_cur

            assert lanes_prev is not None and a_prev is not None and a_cur is not None
            if b_prev is None:
                b_prev = torch.zeros_like(a_prev)
            if b_cur is None:
                b_cur = torch.zeros_like(a_cur)

            p_prev, _ = self._pool_lanes_with_weights(lanes_prev)
            p_shallow, alpha_w = self._pool_lanes_with_weights(lanes)
            features = compute_cycle6_features(
                lanes_prev,
                lanes,
                p_prev,
                p_shallow,
                alpha_w,
                h_sync,
                a_prev,
                a_cur,
                b_prev,
                b_cur,
                eps=self.cfg.rmsnorm_eps,
            )
            ctrl_logits = self.controller(features)
            lam = self.cfg.risk_lambda if risk_lambda is None else float(risk_lambda)
            thr = self.cfg.exit_threshold if threshold is None else float(threshold)
            benefit = self.controller.score_benefit(ctrl_logits, risk_lambda=lam)

            # Decide continuation mask
            if mode == "force_shallow":
                continue_mask = torch.zeros((b, t), dtype=torch.bool, device=input_ids.device)
                do_deep = False
            elif mode == "force_deep":
                continue_mask = torch.ones((b, t), dtype=torch.bool, device=input_ids.device)
                do_deep = True
            elif mode == "force_deep_with_sync":
                _ = float(benefit.reshape(-1)[0].item())
                continue_mask = torch.ones((b, t), dtype=torch.bool, device=input_ids.device)
                do_deep = True
            elif mode == "random":
                draws = torch.rand(
                    (b, t), generator=random_generator, device="cpu"
                ).to(input_ids.device)
                continue_mask = draws < float(random_continue_prob)
                do_deep = bool(continue_mask.any().item())
            else:
                continue_mask = benefit > thr
                do_deep = bool(continue_mask.any().item())

            pooled = p_shallow
            executed_cycles = c_shallow
            if do_deep:
                executed_cycles = c_deep
                if bool(continue_mask.all().item()):
                    st_deep = lanes
                    for cyc in range(c_shallow + 1, c_deep + 1):
                        st_deep, _, _ = _one_cycle(
                            st_deep,
                            h_sync,
                            k_mem_full,
                            v_mem_full,
                            cyc,
                            first_a,
                            first_b,
                            block_mask,
                            dense_mask,
                        )
                    pooled = self._pool_lanes(st_deep)
                else:
                    # Compact only continuing sequences (exact row compaction on batched decode).
                    active_b = continue_mask.any(dim=1).nonzero(as_tuple=False).squeeze(-1)
                    st_sub = lanes.index_select(0, active_b)
                    hs_sub = h_sync.index_select(0, active_b)
                    km_sub = k_mem_full.index_select(0, active_b)
                    vm_sub = v_mem_full.index_select(0, active_b)
                    fa_sub = None if first_a is None else first_a.index_select(0, active_b)
                    fb_sub = None if first_b is None else first_b.index_select(0, active_b)
                    sub_b_mask = None
                    sub_d_mask = None
                    if cache is None and use_intra:
                        sub_doc_ids = compute_doc_ids(
                            input_ids.index_select(0, active_b), eos_id=self.cfg.eos_id
                        )
                        sub_d_mask = build_intra_doc_dense_mask(sub_doc_ids)
                    for cyc in range(c_shallow + 1, c_deep + 1):
                        st_sub, _, _ = _one_cycle(
                            st_sub,
                            hs_sub,
                            km_sub,
                            vm_sub,
                            cyc,
                            fa_sub,
                            fb_sub,
                            sub_b_mask,
                            sub_d_mask,
                        )
                    p_sub = self._pool_lanes(st_sub)
                    pooled = p_shallow.clone()
                    sub_mask = continue_mask.index_select(0, active_b).unsqueeze(-1)
                    pooled[active_b] = torch.where(sub_mask, p_sub, pooled[active_b])

        h_out = self._run_exit(pooled, h_sync, normalize=normalize, alpha=alpha)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            cont_rate = float(continue_mask.float().mean().item())
            diag = {
                "adaptive_mode": mode,
                "shallow_cycles": c_shallow,
                "deep_cycles": c_deep,
                "executed_max_cycles": executed_cycles,
                "continue_rate": cont_rate,
                "realized_mean_cycles": c_shallow + (c_deep - c_shallow) * cont_rate,
                "benefit_mean": float(benefit.detach().float().mean().item()),
                "continue_mask": continue_mask.detach(),
                "features": features.detach(),
            }
        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        adaptive_mode: AdaptiveMode | None = None,
        threshold: float | None = None,
        risk_lambda: float | None = None,
        random_continue_prob: float = 0.5,
        random_generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        h_out, _, diag = self.forward_hidden(
            input_ids,
            adaptive_mode=adaptive_mode,
            threshold=threshold,
            risk_lambda=risk_lambda,
            random_continue_prob=random_continue_prob,
            random_generator=random_generator,
            **kwargs,
        )
        if h_out is None:
            return None, None, diag
        logits = F.linear(h_out, self.tok_emb.weight)
        loss = None
        if targets is not None:
            ce_fn = get_op("cross_entropy", self.kernels.backend_for("cross_entropy"))  # type: ignore[arg-type]
            loss = ce_fn(h_out, self.tok_emb.weight, targets)
        return logits, loss, diag

    @torch.no_grad()
    def generate_asymmetric(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        cycles_answer: int | None = None,
        eos_id: int | None = None,
        gear: str = "compare",
        compare_options: Any = None,
        adaptive_mode: AdaptiveMode | None = None,
        threshold: float | None = None,
        risk_lambda: float | None = None,
        random_continue_prob: float = 0.5,
        random_generator: torch.Generator | None = None,
        decide_once_sticky: bool = False,
    ) -> torch.Tensor:
        if cycles_answer is not None and adaptive_mode is None:
            return super().generate_asymmetric(
                prompt_ids,
                max_new_tokens,
                cycles_answer=cycles_answer,
                eos_id=eos_id,
                gear=gear,
                compare_options=compare_options,
            )
        b, p_len = prompt_ids.shape
        if not p_len or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and nonnegative generation length")
        if max_new_tokens == 0:
            return prompt_ids[:, :0]
        device = prompt_ids.device
        param_dtype = next(self.parameters()).dtype
        use_cuda_bf16 = device.type == "cuda" and param_dtype == torch.float32
        cache_dtype = torch.bfloat16 if use_cuda_bf16 else param_dtype
        cache = self.make_cache(
            batch_size=b,
            max_seq_len=p_len + max_new_tokens + 1,
            dtype=cache_dtype,
            device=device,
        )
        mode: AdaptiveMode = "auto" if adaptive_mode is None else adaptive_mode
        if mode not in ADAPTIVE_MODES:
            raise ValueError(f"Unknown adaptive_mode={mode!r}; expected {ADAPTIVE_MODES}")
        step_kw: dict[str, Any] = {
            "cycles": None,
            "cache": cache,
            "gear": gear,
            "compare_options": compare_options,
            "adaptive_mode": "auto" if mode == "decide_once" else mode,
            "threshold": threshold,
            "risk_lambda": risk_lambda,
            "random_continue_prob": random_continue_prob,
            "random_generator": random_generator,
        }
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16
        ):
            if p_len > 1:
                self.forward(
                    prompt_ids[:, :-1],
                    cycles=self.prefix_cycles,
                    gear=gear,
                    compare_options=compare_options,
                    cache=cache,
                    prefix_only=True,
                )
            logits, _, first_diag = self.forward(
                prompt_ids[:, -1:],
                return_diagnostics=(mode == "decide_once"),
                **step_kw,
            )
            assert logits is not None
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = [next_tok]
            stop_eos = self.cfg.eos_id if eos_id is None else eos_id

            # In `decide_once` mode, incur at most one controller sync on token 0,
            # then run all trailing tokens at fixed depth without controller overhead.
            tail_cycles: int | None = None
            if mode == "decide_once":
                assert first_diag is not None
                if decide_once_sticky and first_diag["executed_max_cycles"] > self.cfg.shallow_cycles:
                    tail_cycles = int(self.cfg.deep_cycles)
                else:
                    tail_cycles = int(self.cfg.shallow_cycles)

            for _ in range(max_new_tokens - 1):
                if b == 1 and int(next_tok.item()) == stop_eos:
                    break
                if tail_cycles is not None:
                    logits, _, _ = self.forward(
                        next_tok,
                        cycles=tail_cycles,
                        cache=cache,
                        gear=gear,
                        compare_options=compare_options,
                    )
                else:
                    logits, _, _ = self.forward(next_tok, **step_kw)
                assert logits is not None
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(next_tok)
        return torch.cat(generated, dim=1)


def load_from_raptor_donor(
    donor_ckpt_or_path: Path | str | dict[str, Any],
    *,
    controller_type: str = "mlp",
    controller_hidden: int = 32,
    shallow_cycles: int = 6,
    deep_cycles: int = 9,
    device: torch.device | str = "cpu",
    kernels: KernelConfig | None = None,
) -> tuple[MantisRaptorAdaptiveTransformer, dict[str, Any]]:
    """Attach an adaptive exit controller to a frozen `mantis_raptor` checkpoint."""
    ckpt = (
        donor_ckpt_or_path
        if isinstance(donor_ckpt_or_path, dict)
        else torch.load(Path(donor_ckpt_or_path), map_location="cpu", weights_only=False)
    )
    arch = ckpt.get("arch") or ckpt.get("model_config", {}).get("arch")
    if arch != "mantis_raptor":
        raise ValueError(f"Expected mantis_raptor donor checkpoint, got arch={arch!r}")

    donor_cfg = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
    adaptive_cfg = MantisRaptorAdaptiveModelConfig(
        **donor_cfg,
        controller_type=controller_type,
        controller_hidden=controller_hidden,
        shallow_cycles=shallow_cycles,
        deep_cycles=deep_cycles,
    )
    model = MantisRaptorAdaptiveTransformer(adaptive_cfg, kernels).to(device)
    mismatch = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if mismatch.unexpected_keys:
        raise ValueError(f"Unexpected donor keys: {mismatch.unexpected_keys}")
    if any(not k.startswith("controller.") for k in mismatch.missing_keys):
        raise ValueError(f"Unexpected missing backbone keys: {mismatch.missing_keys}")
    model.freeze_backbone()
    return model, ckpt
