"""Model-agnostic inspection adapter for Loop30, ProbeLoop-50M, and future Project Hula architectures."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.blocks import TransformerBlock
from shared.kernels.reference import apply_rope_single_ref, repeat_kv, rmsnorm_ref


@dataclass
class ForwardTrace:
    """Rich single-prompt forward trace for Logit Lens, Loop Effort, and Attention Tracing."""

    stages: list[tuple[str, torch.Tensor]]  # (stage_name, hidden [B, T, D] in FP32)
    loop_stage_indices: list[int]           # Indices into `stages` corresponding to loop iterations (pass 1..2 or round 1..R)
    attn_probs: dict[str, torch.Tensor]     # layer_label -> [B, Hq, T_q, T_k] in FP32
    token_signals: dict[str, torch.Tensor] = field(default_factory=dict)  # e.g. gate_p2 [B, T], probe_d_rms [B, T]


def _manual_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 causal GQA returning both output [B, Hq, T, Dh] and probabilities [B, Hq, T, T]."""
    b, hq, t, d = q.shape
    hkv = k.shape[1]
    n_rep = hq // hkv
    k_exp = repeat_kv(k, n_rep).float()
    v_exp = repeat_kv(v, n_rep).float()
    scores = torch.matmul(q.float(), k_exp.transpose(-2, -1)) / math.sqrt(d)
    mask = torch.tril(torch.ones(t, k.shape[2], dtype=torch.bool, device=q.device))
    scores = scores.masked_fill(~mask.view(1, 1, t, k.shape[2]), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_exp)
    return out.to(q.dtype), probs


class ModelAdapter:
    """Uniform introspection interface over any Project Hula model."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.cfg = model.cfg  # type: ignore[attr-defined]
        self.arch: str = getattr(model, "ARCH", "unknown")

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def iter_blocks(self) -> list[tuple[str, TransformerBlock]]:
        out: list[tuple[str, TransformerBlock]] = []
        for i, blk in enumerate(getattr(self.model, "input_blocks", [])):
            out.append((f"in{i}", blk))
        for i, blk in enumerate(getattr(self.model, "core_blocks", [])):
            out.append((f"core{i}", blk))
        for i, blk in enumerate(getattr(self.model, "output_blocks", [])):
            out.append((f"out{i}", blk))
        return out

    def iter_weight_matrices(self) -> list[tuple[str, torch.Tensor]]:
        mats: list[tuple[str, torch.Tensor]] = []
        for name, p in self.model.named_parameters():
            if p.ndim == 2:
                mats.append((name, p.detach()))
        return mats

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project any intermediate residual state [..., D] via final_norm + tied tok_emb (Logit Lens)."""
        h_f = hidden.float()
        w_norm = self.model.final_norm.weight.float()  # type: ignore[union-attr]
        eps = float(self.model.final_norm.eps)  # type: ignore[union-attr]
        normed = rmsnorm_ref(h_f, w_norm, eps)
        return F.linear(normed, self.model.tok_emb.weight.float())  # type: ignore[union-attr]

    @torch.no_grad()
    def trace_forward(
        self,
        input_ids: torch.Tensor,
        n_rounds: int | None = None,
        capture_attn: bool = True,
    ) -> ForwardTrace:
        """Trace residual states and attention maps across every block and loop iteration."""
        if self.arch == "probeloop50":
            return self._trace_probeloop50(input_ids, n_rounds=n_rounds, capture_attn=capture_attn)
        if self.arch == "loop30":
            return self._trace_loop30(input_ids, capture_attn=capture_attn)
        raise ValueError(f"Unsupported architecture for trace_forward: {self.arch}")

    def _trace_loop30(self, input_ids: torch.Tensor, capture_attn: bool = True) -> ForwardTrace:
        m: Any = self.model
        b, t = input_ids.shape
        cos = m.rope_cos[:, :, :t, :]
        sin = m.rope_sin[:, :, :t, :]
        stages: list[tuple[str, torch.Tensor]] = []
        loop_indices: list[int] = []
        attn_probs: dict[str, torch.Tensor] = {}
        token_signals: dict[str, torch.Tensor] = {}

        x = m.tok_emb(input_ids).float()
        stages.append(("embed", x.clone()))

        def run_self_block(label: str, blk: TransformerBlock, cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            z = rmsnorm_ref(cur, blk.attn_norm.weight.float(), blk.attn_norm.eps)
            q = apply_rope_single_ref(F.linear(z, blk.wq.weight.float()).view(b, t, blk.n_q_heads, blk.head_dim).transpose(1, 2), cos, sin)
            k = apply_rope_single_ref(F.linear(z, blk.wk.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2), cos, sin)
            v = F.linear(z, blk.wv.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
            out, probs = _manual_causal_attn(q, k, v)
            if capture_attn:
                attn_probs[label] = probs.detach()
            cur = cur + F.linear(out.transpose(1, 2).contiguous().view(b, t, -1), blk.wo.weight.float())
            zm = rmsnorm_ref(cur, blk.mlp_norm.weight.float(), blk.mlp_norm.eps)
            mlp_out = F.linear(F.silu(F.linear(zm, blk.w_gate.weight.float())) * F.linear(zm, blk.w_up.weight.float()), blk.w_down.weight.float())
            cur = cur + mlp_out
            return cur, k, v

        for i, blk in enumerate(m.input_blocks):
            x, _, _ = run_self_block(f"in{i}", blk, x)
            stages.append((f"in{i}", x.clone()))

        if m.cfg.mode == "one_pass":
            for c_idx, blk in enumerate(m.core_blocks):
                x, _, _ = run_self_block(f"c{c_idx}_p1", blk, x)
                stages.append((f"c{c_idx}_p1", x.clone()))
            loop_indices.append(len(stages) - 1)
        else:
            p1_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for c_idx, blk in enumerate(m.core_blocks):
                ga = m.core_gates[f"c{c_idx}_p1_attn"]
                z = rmsnorm_ref(x, blk.attn_norm.weight.float(), blk.attn_norm.eps)
                g_a = torch.sigmoid(F.linear(z, ga.weight.float().unsqueeze(0), ga.bias.float()))
                q = apply_rope_single_ref(F.linear(z, blk.wq.weight.float()).view(b, t, blk.n_q_heads, blk.head_dim).transpose(1, 2), cos, sin)
                k = apply_rope_single_ref(F.linear(z, blk.wk.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2), cos, sin)
                v = F.linear(z, blk.wv.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
                out, probs = _manual_causal_attn(q, k, v)
                if capture_attn:
                    attn_probs[f"c{c_idx}_p1"] = probs.detach()
                x = x + g_a * F.linear(out.transpose(1, 2).contiguous().view(b, t, -1), blk.wo.weight.float())
                gm = m.core_gates[f"c{c_idx}_p1_mlp"]
                zm = rmsnorm_ref(x, blk.mlp_norm.weight.float(), blk.mlp_norm.eps)
                g_m = torch.sigmoid(F.linear(zm, gm.weight.float().unsqueeze(0), gm.bias.float()))
                mlp_out = F.linear(F.silu(F.linear(zm, blk.w_gate.weight.float())) * F.linear(zm, blk.w_up.weight.float()), blk.w_down.weight.float())
                x = x + g_m * mlp_out
                p1_kvs.append((k, v))
                stages.append((f"c{c_idx}_p1", x.clone()))
            loop_indices.append(len(stages) - 1)

            p2_gate_list: list[torch.Tensor] = []
            for c_idx, blk in enumerate(m.core_blocks):
                ga = m.core_gates[f"c{c_idx}_p2_attn"]
                anorm = m.core_p2_norms[f"c{c_idx}_attn"] if m.cfg.unshare_pass2_norms else blk.attn_norm
                z = rmsnorm_ref(x, anorm.weight.float(), anorm.eps)
                g_a = torch.sigmoid(F.linear(z, ga.weight.float().unsqueeze(0), ga.bias.float()))
                p2_gate_list.append(g_a.squeeze(-1))
                q = apply_rope_single_ref(F.linear(z, blk.wq.weight.float()).view(b, t, blk.n_q_heads, blk.head_dim).transpose(1, 2), cos, sin)
                k2 = apply_rope_single_ref(F.linear(z, blk.wk.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2), cos, sin)
                v2 = F.linear(z, blk.wv.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
                k1, v1 = p1_kvs[c_idx]
                n_rep = blk.n_q_heads // blk.n_kv_heads
                k_cat = torch.cat([repeat_kv(k1, n_rep), repeat_kv(k2, n_rep)], dim=2)
                v_cat = torch.cat([repeat_kv(v1, n_rep), repeat_kv(v2, n_rep)], dim=2)
                scores = torch.matmul(q, k_cat.transpose(-2, -1)) / math.sqrt(blk.head_dim)
                if m.local_kv_head_bias is not None:
                    scores[:, :, :, t:] = scores[:, :, :, t:] + m.local_kv_head_bias[c_idx].float().view(1, blk.n_q_heads, 1, 1)
                pos = torch.arange(t, device=q.device)
                qp = pos.view(1, 1, t, 1)
                kp = pos.view(1, 1, 1, t)
                allowed = torch.cat([kp <= qp, ((qp - kp) >= 0) & ((qp - kp) < m.cfg.local_window)], dim=-1)
                scores = scores.masked_fill(~allowed, float("-inf"))
                probs_full = torch.softmax(scores, dim=-1)
                out = torch.matmul(probs_full, v_cat)
                if capture_attn:
                    # Combine global+local mass per source position for clean T x T visualization
                    attn_probs[f"c{c_idx}_p2"] = (probs_full[:, :, :, :t] + probs_full[:, :, :, t:]).detach()
                x = x + g_a * F.linear(out.transpose(1, 2).contiguous().view(b, t, -1), blk.wo.weight.float())
                gm = m.core_gates[f"c{c_idx}_p2_mlp"]
                mnorm = m.core_p2_norms[f"c{c_idx}_mlp"] if m.cfg.unshare_pass2_norms else blk.mlp_norm
                zm = rmsnorm_ref(x, mnorm.weight.float(), mnorm.eps)
                g_m = torch.sigmoid(F.linear(zm, gm.weight.float().unsqueeze(0), gm.bias.float()))
                p2_gate_list.append(g_m.squeeze(-1))
                mlp_out = F.linear(F.silu(F.linear(zm, blk.w_gate.weight.float())) * F.linear(zm, blk.w_up.weight.float()), blk.w_down.weight.float())
                x = x + g_m * mlp_out
                stages.append((f"c{c_idx}_p2", x.clone()))
            loop_indices.append(len(stages) - 1)
            token_signals["gate_p2_mean"] = torch.stack(p2_gate_list, dim=0).mean(dim=0)

        for o_idx, blk in enumerate(m.output_blocks):
            x, _, _ = run_self_block(f"out{o_idx}", blk, x)
            stages.append((f"out{o_idx}", x.clone()))

        return ForwardTrace(stages=stages, loop_stage_indices=loop_indices, attn_probs=attn_probs, token_signals=token_signals)

    def _trace_probeloop50(
        self,
        input_ids: torch.Tensor,
        n_rounds: int | None = None,
        capture_attn: bool = True,
    ) -> ForwardTrace:
        m: Any = self.model
        b, t = input_ids.shape
        cos = m.rope_cos[:, :, :t, :]
        sin = m.rope_sin[:, :, :t, :]
        stages: list[tuple[str, torch.Tensor]] = []
        loop_indices: list[int] = []
        attn_probs: dict[str, torch.Tensor] = {}
        token_signals: dict[str, torch.Tensor] = {}

        x = m.tok_emb(input_ids).float()
        stages.append(("embed", x.clone()))

        def run_self_block(label: str, blk: TransformerBlock, cur: torch.Tensor) -> torch.Tensor:
            z = rmsnorm_ref(cur, blk.attn_norm.weight.float(), blk.attn_norm.eps)
            q = apply_rope_single_ref(F.linear(z, blk.wq.weight.float()).view(b, t, blk.n_q_heads, blk.head_dim).transpose(1, 2), cos, sin)
            k = apply_rope_single_ref(F.linear(z, blk.wk.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2), cos, sin)
            v = F.linear(z, blk.wv.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
            out, probs = _manual_causal_attn(q, k, v)
            if capture_attn:
                attn_probs[label] = probs.detach()
            cur = cur + F.linear(out.transpose(1, 2).contiguous().view(b, t, -1), blk.wo.weight.float())
            zm = rmsnorm_ref(cur, blk.mlp_norm.weight.float(), blk.mlp_norm.eps)
            mlp_out = F.linear(F.silu(F.linear(zm, blk.w_gate.weight.float())) * F.linear(zm, blk.w_up.weight.float()), blk.w_down.weight.float())
            return cur + mlp_out

        for i, blk in enumerate(m.input_blocks):
            x = run_self_block(f"in{i}", blk, x)
            stages.append((f"in{i}", x.clone()))

        c_mem = rmsnorm_ref(x, m.mem_norm.weight.float(), m.mem_norm.eps)
        core_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk in m.core_blocks:
            k = apply_rope_single_ref(F.linear(c_mem, blk.wk.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2), cos, sin)
            v = F.linear(c_mem, blk.wv.weight.float()).view(b, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
            core_kv.append((k, v))

        def eval_core_manual(z_in: torch.Tensor, round_tag: str | None) -> torch.Tensor:
            cur = z_in
            for c_idx, blk in enumerate(m.core_blocks):
                za = rmsnorm_ref(cur, blk.attn_norm.weight.float(), blk.attn_norm.eps)
                q = apply_rope_single_ref(F.linear(za, blk.wq.weight.float()).view(cur.shape[0], t, blk.n_q_heads, blk.head_dim).transpose(1, 2), cos, sin)
                kc, vc = core_kv[c_idx]
                if cur.shape[0] != kc.shape[0]:
                    rep = cur.shape[0] // kc.shape[0]
                    kc = kc.repeat(rep, 1, 1, 1)
                    vc = vc.repeat(rep, 1, 1, 1)
                out, probs = _manual_causal_attn(q, kc, vc)
                if capture_attn and round_tag is not None:
                    # Average pos/neg branch probs when paired
                    p_avg = probs.view(-1, b, blk.n_q_heads, t, t).mean(dim=0)
                    attn_probs[f"{round_tag}_c{c_idx}"] = p_avg.detach()
                cur = cur + F.linear(out.transpose(1, 2).contiguous().view(cur.shape[0], t, -1), blk.wo.weight.float())
                zm = rmsnorm_ref(cur, blk.mlp_norm.weight.float(), blk.mlp_norm.eps)
                mlp_out = F.linear(F.silu(F.linear(zm, blk.w_gate.weight.float())) * F.linear(zm, blk.w_up.weight.float()), blk.w_down.weight.float())
                cur = cur + mlp_out
            return cur

        if m.cfg.mode == "warmstart":
            h = eval_core_manual(x, "r1")
            stages.append(("r1", h.clone()))
            loop_indices.append(len(stages) - 1)
        elif m.cfg.mode == "ordinary_recurrence":
            rounds = m.cfg.eval_rounds if n_rounds is None else n_rounds
            h = x
            for r in range(rounds):
                h = eval_core_manual(h, f"r{r + 1}")
                stages.append((f"r{r + 1}", h.clone()))
                loop_indices.append(len(stages) - 1)
        else:
            rounds = m.cfg.eval_rounds if n_rounds is None else n_rounds
            h = x
            s = torch.zeros_like(h)
            d_rms_rounds: list[torch.Tensor] = []
            u_upd_rounds: list[torch.Tensor] = []
            for r in range(rounds):
                if m.cfg.mode == "random_probe":
                    v = torch.randn_like(h)
                else:
                    v = F.linear(F.gelu(F.linear(torch.cat([h, s], dim=-1), m.probe_controller.fc1.weight.float())), m.probe_controller.fc2.weight.float())
                u = v / v.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=m.cfg.rms_eps)
                a = m.cfg.probe_scale * h.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=m.cfg.h_min_rms)
                yp, yn = eval_core_manual(torch.cat([h + a * u, h - a * u], dim=0), f"r{r + 1}").chunk(2, dim=0)
                d = (yp - yn - 2.0 * a * u) / (2.0 * a)
                d_rms = d.pow(2).mean(dim=-1, keepdim=True).sqrt()
                s_new = d * (m.cfg.response_clip / d_rms.clamp(min=m.cfg.rms_eps)).clamp(max=1.0)
                midpoint = 0.5 * (yp + yn)
                if m.cfg.mode == "mean_only" or m.update_controller is None:
                    u_delta = torch.zeros_like(h)
                else:
                    u_raw = F.linear(
                        F.gelu(F.linear(torch.cat([u, s_new, s], dim=-1), m.update_controller.fc1.weight.float())),
                        m.update_controller.fc2.weight.float(),
                    )
                    u_delta = m.cfg.update_scale * u_raw
                h = midpoint + u_delta
                s = s_new
                d_rms_rounds.append(d_rms.squeeze(-1))
                u_upd_rounds.append(u_delta.pow(2).mean(dim=-1).sqrt())
                stages.append((f"r{r + 1}", h.clone()))
                loop_indices.append(len(stages) - 1)
            token_signals["probe_d_rms"] = torch.stack(d_rms_rounds, dim=0).mean(dim=0)
            token_signals["u_update_rms"] = torch.stack(u_upd_rounds, dim=0).mean(dim=0)

        x_out = h
        for o_idx, blk in enumerate(m.output_blocks):
            x_out = run_self_block(f"out{o_idx}", blk, x_out)
            stages.append((f"out{o_idx}", x_out.clone()))

        return ForwardTrace(stages=stages, loop_stage_indices=loop_indices, attn_probs=attn_probs, token_signals=token_signals)

    def build_core_jacobian_fn(
        self,
        input_ids: torch.Tensor,
        token_pos: int,
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor], torch.Tensor | None]:
        """Build a pure FP32 `jacrev`-compatible single-token core step `F(h_t) -> h_next` at `token_pos`.

        Returns `(h_init [D], step_fn, optional_probe_u [D])`.
        """
        m: Any = self.model
        assert input_ids.shape[0] == 1
        t = input_ids.shape[1]
        assert 0 <= token_pos < t
        cos_all = m.rope_cos[:, :, :t, :].float()
        sin_all = m.rope_sin[:, :, :t, :].float()
        cos_t = cos_all[:, :, token_pos : token_pos + 1, :]
        sin_t = sin_all[:, :, token_pos : token_pos + 1, :]

        with torch.no_grad():
            trace = self.trace_forward(input_ids, capture_attn=False)
            in_end_name = f"in{m.cfg.n_input_blocks - 1}"
            e_full = dict(trace.stages)[in_end_name].float()  # [1, T, D]
            h_init = e_full[0, token_pos].detach().clone()

        if self.arch == "probeloop50":
            with torch.no_grad():
                c_mem = rmsnorm_ref(e_full, m.mem_norm.weight.float(), m.mem_norm.eps)
                prefix_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
                for blk in m.core_blocks:
                    k = apply_rope_single_ref(
                        F.linear(c_mem, blk.wk.weight.float()).view(1, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2),
                        cos_all,
                        sin_all,
                    )[:, :, : token_pos + 1, :]
                    v = F.linear(c_mem, blk.wv.weight.float()).view(1, t, blk.n_kv_heads, blk.head_dim).transpose(1, 2)[
                        :, :, : token_pos + 1, :
                    ]
                    n_rep = blk.n_q_heads // blk.n_kv_heads
                    prefix_kv.append((repeat_kv(k, n_rep).detach(), repeat_kv(v, n_rep).detach()))

                probe_u: torch.Tensor | None = None
                if m.probe_controller is not None:
                    hs0 = torch.cat([h_init, torch.zeros_like(h_init)], dim=-1)
                    v0 = F.linear(F.gelu(F.linear(hs0, m.probe_controller.fc1.weight.float())), m.probe_controller.fc2.weight.float())
                    probe_u = (v0 / v0.pow(2).mean().sqrt().clamp(min=m.cfg.rms_eps)).detach()

            def step_fn(h_vec: torch.Tensor) -> torch.Tensor:
                cur = h_vec.view(1, 1, -1)
                for c_idx, blk in enumerate(m.core_blocks):
                    za = rmsnorm_ref(cur, blk.attn_norm.weight.float(), blk.attn_norm.eps)
                    q = apply_rope_single_ref(
                        F.linear(za, blk.wq.weight.float()).view(1, 1, blk.n_q_heads, blk.head_dim).transpose(1, 2),
                        cos_t,
                        sin_t,
                    )
                    k_att, v_att = prefix_kv[c_idx]
                    scores = torch.matmul(q, k_att.transpose(-2, -1)) / math.sqrt(blk.head_dim)
                    probs = torch.softmax(scores, dim=-1)
                    out = torch.matmul(probs, v_att).transpose(1, 2).reshape(1, 1, -1)
                    cur = cur + F.linear(out, blk.wo.weight.float())
                    zm = rmsnorm_ref(cur, blk.mlp_norm.weight.float(), blk.mlp_norm.eps)
                    mlp_out = F.linear(
                        F.silu(F.linear(zm, blk.w_gate.weight.float())) * F.linear(zm, blk.w_up.weight.float()),
                        blk.w_down.weight.float(),
                    )
                    cur = cur + mlp_out
                return cur.view(-1)

            return h_init, step_fn, probe_u

        # Loop30: single-token Pass-1 (or gated Pass-1) 4-block core map holding prefix keys 0..token_pos-1 fixed
        with torch.no_grad():
            prefix_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
            cur_p = e_full[:, :token_pos, :] if token_pos > 0 else None
            cos_p = cos_all[:, :, :token_pos, :]
            sin_p = sin_all[:, :, :token_pos, :]
            for c_idx, blk in enumerate(m.core_blocks):
                if cur_p is not None:
                    z = rmsnorm_ref(cur_p, blk.attn_norm.weight.float(), blk.attn_norm.eps)
                    k = apply_rope_single_ref(
                        F.linear(z, blk.wk.weight.float()).view(1, token_pos, blk.n_kv_heads, blk.head_dim).transpose(1, 2),
                        cos_p,
                        sin_p,
                    )
                    v = F.linear(z, blk.wv.weight.float()).view(1, token_pos, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
                    prefix_kvs.append((k.detach(), v.detach()))
                    q = apply_rope_single_ref(
                        F.linear(z, blk.wq.weight.float()).view(1, token_pos, blk.n_q_heads, blk.head_dim).transpose(1, 2),
                        cos_p,
                        sin_p,
                    )
                    out, _ = _manual_causal_attn(q, k, v)
                    upd_a = F.linear(out.transpose(1, 2).contiguous().view(1, token_pos, -1), blk.wo.weight.float())
                    if m.cfg.mode == "two_pass_gated":
                        ga = m.core_gates[f"c{c_idx}_p1_attn"]
                        upd_a = torch.sigmoid(F.linear(z, ga.weight.float().unsqueeze(0), ga.bias.float())) * upd_a
                    cur_p = cur_p + upd_a
                    zm = rmsnorm_ref(cur_p, blk.mlp_norm.weight.float(), blk.mlp_norm.eps)
                    upd_m = F.linear(F.silu(F.linear(zm, blk.w_gate.weight.float())) * F.linear(zm, blk.w_up.weight.float()), blk.w_down.weight.float())
                    if m.cfg.mode == "two_pass_gated":
                        gm = m.core_gates[f"c{c_idx}_p1_mlp"]
                        upd_m = torch.sigmoid(F.linear(zm, gm.weight.float().unsqueeze(0), gm.bias.float())) * upd_m
                    cur_p = cur_p + upd_m
                else:
                    prefix_kvs.append(
                        (
                            torch.empty(1, blk.n_kv_heads, 0, blk.head_dim, device=h_init.device),
                            torch.empty(1, blk.n_kv_heads, 0, blk.head_dim, device=h_init.device),
                        )
                    )

        def loop30_step_fn(h_vec: torch.Tensor) -> torch.Tensor:
            cur = h_vec.view(1, 1, -1)
            for c_idx, blk in enumerate(m.core_blocks):
                za = rmsnorm_ref(cur, blk.attn_norm.weight.float(), blk.attn_norm.eps)
                q = apply_rope_single_ref(
                    F.linear(za, blk.wq.weight.float()).view(1, 1, blk.n_q_heads, blk.head_dim).transpose(1, 2),
                    cos_t,
                    sin_t,
                )
                k_cur = apply_rope_single_ref(
                    F.linear(za, blk.wk.weight.float()).view(1, 1, blk.n_kv_heads, blk.head_dim).transpose(1, 2),
                    cos_t,
                    sin_t,
                )
                v_cur = F.linear(za, blk.wv.weight.float()).view(1, 1, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
                k_pre, v_pre = prefix_kvs[c_idx]
                n_rep = blk.n_q_heads // blk.n_kv_heads
                k_att = repeat_kv(torch.cat([k_pre, k_cur], dim=2), n_rep)
                v_att = repeat_kv(torch.cat([v_pre, v_cur], dim=2), n_rep)
                scores = torch.matmul(q, k_att.transpose(-2, -1)) / math.sqrt(blk.head_dim)
                probs = torch.softmax(scores, dim=-1)
                out = torch.matmul(probs, v_att).transpose(1, 2).reshape(1, 1, -1)
                upd_a = F.linear(out, blk.wo.weight.float())
                if m.cfg.mode == "two_pass_gated":
                    ga = m.core_gates[f"c{c_idx}_p1_attn"]
                    upd_a = torch.sigmoid(F.linear(za, ga.weight.float().unsqueeze(0), ga.bias.float())) * upd_a
                cur = cur + upd_a
                zm = rmsnorm_ref(cur, blk.mlp_norm.weight.float(), blk.mlp_norm.eps)
                upd_m = F.linear(
                    F.silu(F.linear(zm, blk.w_gate.weight.float())) * F.linear(zm, blk.w_up.weight.float()),
                    blk.w_down.weight.float(),
                )
                if m.cfg.mode == "two_pass_gated":
                    gm = m.core_gates[f"c{c_idx}_p1_mlp"]
                    upd_m = torch.sigmoid(F.linear(zm, gm.weight.float().unsqueeze(0), gm.bias.float())) * upd_m
                cur = cur + upd_m
            return cur.view(-1)

        return h_init, loop30_step_fn, None

    @torch.no_grad()
    def submodule_attribution(self, input_ids: torch.Tensor) -> dict[str, Any]:
        """Architecture-specific bypass / submodule attribution check."""
        m: Any = self.model
        if self.arch == "probeloop50" and m.cfg.mode in ("probe", "random_probe") and m.update_controller is not None:
            b, t = input_ids.shape
            cos = m.rope_cos[:, :, :t, :]
            sin = m.rope_sin[:, :, :t, :]
            x = m.tok_emb(input_ids).float()
            for i, blk in enumerate(m.input_blocks):
                x = m._causal_self_block(blk, x, cos, sin, None, True, i, 0)
            c_mem = rmsnorm_ref(x, m.mem_norm.weight.float(), m.mem_norm.eps)
            ckv = m._project_core_memory_kv(c_mem, cos, sin, None, 0)
            h = x
            s = torch.zeros_like(h)
            rounds_out = []
            for r in range(m.cfg.eval_rounds):
                if m.cfg.mode == "random_probe":
                    v = torch.randn_like(h)
                else:
                    v = m.probe_controller(torch.cat([h, s], dim=-1))
                u = v / v.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=m.cfg.rms_eps)
                a = m.cfg.probe_scale * h.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=m.cfg.h_min_rms)
                yp, yn = m._eval_core(torch.cat([h + a * u, h - a * u], dim=0), ckv, cos, sin, 0).chunk(2, dim=0)
                d = (yp - yn - 2.0 * a * u) / (2.0 * a)
                s_new = d * (m.cfg.response_clip / d.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=m.cfg.rms_eps)).clamp(max=1.0)
                z = torch.zeros_like(u)
                u_full = m.cfg.update_scale * m.update_controller(torch.cat([u, s_new, s], dim=-1))
                u_no_u = m.cfg.update_scale * m.update_controller(torch.cat([z, s_new, s], dim=-1))
                u_no_snew = m.cfg.update_scale * m.update_controller(torch.cat([u, z, s], dim=-1))
                u_no_s = m.cfg.update_scale * m.update_controller(torch.cat([u, s_new, z], dim=-1))
                rms = lambda zt: float(zt.pow(2).mean().sqrt().item())
                rounds_out.append(
                    {
                        "round": r + 1,
                        "u_full_rms": rms(u_full),
                        "drop_u_diff": rms(u_full - u_no_u),
                        "drop_snew_diff": rms(u_full - u_no_snew),
                        "drop_s_diff": rms(u_full - u_no_s),
                    }
                )
                h = 0.5 * (yp + yn) + u_full
                s = s_new
            return {"type": "probeloop_u_slice_attribution", "rounds": rounds_out}

        if self.arch == "loop30" and m.cfg.mode == "two_pass_gated":
            _, _, diag = m(input_ids, collect_diagnostics=True)
            return {"type": "loop30_gate_diagnostics", "gates": diag["gates"] if diag else {}}

        return {"type": "none"}
