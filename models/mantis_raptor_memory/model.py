"""Mantis-Raptor-Memory: 4-head 64-slot QK-normed episodic memory with learned null key."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.mantis_raptor.model import MantisRaptorTransformer
from models.mantis_raptor_memory.config import (
    RAPTOR_MEMORY_ARCH,
    MantisRaptorMemoryModelConfig,
)
from models.mantis_raptor_memory.parser import (
    EventSpan,
    StreamingMazeEventParser,
    parse_maze_events,
)
from models.trapdoor24.model import (
    PerHeadRMSNorm,
    Trapdoor24KVCache,
    parameter_free_rms,
)
from shared.blocks import build_intra_doc_dense_mask, compute_doc_ids
from shared.kernels.registry import KernelConfig, get_op


@dataclass(frozen=True)
class MemoryIntervention:
    """Causal interventions for episodic memory evaluation."""

    close_gates: bool = False
    # Map `(batch_idx, event_idx)` -> `(k_replacement [4, H_d], v_replacement [4, H_d])`
    swap_events: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] | None = None


class EpisodicInteractionMemory(nn.Module):
    """Four typed 16-wide retrieval heads over up to 64 completed interactions plus a null slot.

    Head 0 (Boundary -> Boundary): context at completed event
    Head 1 (Origin   -> Action):   which way did I go from here?
    Head 2 (Action   -> Outcome):  what happened after that move?
    Head 3 (Outcome  -> Action):   which move brought me here?
    """

    def __init__(self, cfg: MantisRaptorMemoryModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.max_events = cfg.memory_max_events
        self.n_heads = cfg.memory_n_heads
        self.head_dim = cfg.memory_head_dim
        self.mem_dim = cfg.memory_dim
        self.read_cycles = tuple(cfg.memory_read_cycles)
        self.cycle_to_idx = {c: i for i, c in enumerate(self.read_cycles)}
        self.rmsnorm_eps = cfg.rmsnorm_eps
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.zero_content_recency = bool(cfg.memory_zero_content_recency)

        self.w_q = nn.Linear(cfg.d_model, self.mem_dim, bias=False)
        self.w_k = nn.Parameter(
            torch.empty(self.n_heads, self.head_dim, cfg.d_model)
        )
        self.w_v = nn.Parameter(
            torch.empty(self.n_heads, self.head_dim, cfg.d_model)
        )
        self.w_o = nn.Linear(self.mem_dim, cfg.d_model, bias=False)

        self.q_norm = PerHeadRMSNorm(self.head_dim, eps=cfg.rmsnorm_eps)
        self.k_norm = PerHeadRMSNorm(self.head_dim, eps=cfg.rmsnorm_eps)
        self.k_null = nn.Parameter(torch.empty(self.n_heads, self.head_dim))
        self.recency_slope = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        self.recency_newest = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        self.cycle_gates = nn.Parameter(
            torch.zeros(len(self.read_cycles), dtype=torch.float32)
        )
        self.reset_parameters(cfg.init_std)

    def reset_parameters(self, init_std: float) -> None:
        nn.init.normal_(self.w_q.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_k, mean=0.0, std=init_std)
        nn.init.normal_(self.w_v, mean=0.0, std=init_std)
        nn.init.normal_(self.w_o.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.k_null, mean=0.0, std=init_std)
        nn.init.ones_(self.q_norm.weight)
        nn.init.ones_(self.k_norm.weight)
        nn.init.zeros_(self.recency_slope)
        nn.init.zeros_(self.recency_newest)
        nn.init.zeros_(self.cycle_gates)

    def _span_summary(self, h_row: torch.Tensor, start: int, end: int) -> torch.Tensor:
        return parameter_free_rms(h_row[start:end].float().mean(dim=0), self.rmsnorm_eps)

    def project_event_vectors(
        self,
        origin_h: torch.Tensor,
        action_h: torch.Tensor,
        outcome_h: torch.Tensor,
        boundary_h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project `(origin, action, outcome, boundary)` summaries `[..., D]` into `K, V [..., 4, H_d]`."""
        k_src = torch.stack((boundary_h, origin_h, action_h, outcome_h), dim=-2).float()
        v_src = torch.stack((boundary_h, action_h, outcome_h, action_h), dim=-2).float()
        k_raw = torch.einsum("...hd,hkd->...hk", k_src, self.w_k.float())
        v_raw = torch.einsum("...hd,hkd->...hk", v_src, self.w_v.float())
        k_hat = self.k_norm(k_raw)
        return k_hat, v_raw

    def encode_sequence_events(
        self,
        h_sync: torch.Tensor,
        batch_events: list[list[EventSpan]],
        *,
        intervention: MemoryIntervention | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Project each sequence's completed events once into `[B, E_max, 4, H_d]` preserving gradients."""
        b = h_sync.shape[0]
        device = h_sync.device
        e_max = max((len(ev) for ev in batch_events), default=0)
        if e_max == 0:
            return None

        origin_rows = []
        action_rows = []
        outcome_rows = []
        boundary_rows = []
        valid_mask = torch.zeros((b, e_max), dtype=torch.bool, device=device)
        end_pos = torch.full((b, e_max), 1 << 30, dtype=torch.long, device=device)
        evt_doc_id = torch.full((b, e_max), -1, dtype=torch.long, device=device)
        zero_vec = h_sync.new_zeros(self.d_model, dtype=torch.float32)

        for bi, ev_list in enumerate(batch_events):
            h_row = h_sync[bi]
            o_list, a_list, out_list, b_list = [], [], [], []
            for j, ev in enumerate(ev_list):
                o_list.append(self._span_summary(h_row, ev.origin_start, ev.origin_end))
                a_list.append(self._span_summary(h_row, ev.action_start, ev.action_end))
                out_list.append(self._span_summary(h_row, ev.outcome_start, ev.outcome_end))
                b_list.append(
                    parameter_free_rms(h_row[ev.boundary_pos].float(), self.rmsnorm_eps)
                )
                valid_mask[bi, j] = True
                end_pos[bi, j] = ev.boundary_pos
                evt_doc_id[bi, j] = ev.doc_id
            for _ in range(e_max - len(ev_list)):
                o_list.append(zero_vec)
                a_list.append(zero_vec)
                out_list.append(zero_vec)
                b_list.append(zero_vec)
            origin_rows.append(torch.stack(o_list, dim=0))
            action_rows.append(torch.stack(a_list, dim=0))
            outcome_rows.append(torch.stack(out_list, dim=0))
            boundary_rows.append(torch.stack(b_list, dim=0))

        k_hat, v_raw = self.project_event_vectors(
            torch.stack(origin_rows, dim=0),
            torch.stack(action_rows, dim=0),
            torch.stack(outcome_rows, dim=0),
            torch.stack(boundary_rows, dim=0),
        )
        if intervention is not None and intervention.swap_events:
            k_hat = k_hat.clone()
            v_raw = v_raw.clone()
            for (bi, ej), (k_rep, v_rep) in intervention.swap_events.items():
                if 0 <= bi < b and 0 <= ej < e_max:
                    k_hat[bi, ej] = k_rep.to(device=device, dtype=k_hat.dtype)
                    v_raw[bi, ej] = v_rep.to(device=device, dtype=v_raw.dtype)
        return {
            "k_hat": k_hat,
            "v_raw": v_raw,
            "valid": valid_mask,
            "end_pos": end_pos,
            "doc_id": evt_doc_id,
        }

    @torch.no_grad()
    def prepare_read_meta(
        self,
        event_state: dict[str, torch.Tensor] | None,
        *,
        tok_pos: torch.Tensor,
        tok_doc_id: torch.Tensor,
    ) -> dict[str, Any] | None:
        """Precompute cycle-invariant causal masks and log-age tables once per forward pass."""
        if event_state is None:
            return None
        device = tok_pos.device
        valid = event_state["valid"]
        end_pos = event_state["end_pos"]
        evt_doc = event_state["doc_id"]
        e_len = int(valid.shape[1])

        pos_ok = end_pos.unsqueeze(1) <= tok_pos.unsqueeze(-1)
        doc_ok = evt_doc.unsqueeze(1) == tok_doc_id.unsqueeze(-1)
        causal_ok = valid.unsqueeze(1) & pos_ok & doc_ok

        idx_grid = torch.arange(e_len, device=device).view(1, 1, e_len)
        latest = torch.where(
            causal_ok, idx_grid, torch.full_like(idx_grid, -1)
        ).amax(dim=-1, keepdim=True)
        age = (latest - idx_grid).clamp_min(0)
        eligible = causal_ok & (age < self.max_events)
        has_any = eligible.any(dim=-1)
        log_age = torch.log1p(age.float()).unsqueeze(1)
        is_newest = (age == 0).float().unsqueeze(1)
        head_mask = (
            torch.tensor([1.0, 0.0, 1.0, 0.0], device=device)
            if self.zero_content_recency
            else None
        )
        return {
            "eligible": eligible,
            "has_any": has_any,
            "any_eligible": None if torch.is_grad_enabled() else bool(has_any.any().item()),
            "log_age": log_age,
            "is_newest": is_newest,
            "head_mask": head_mask,
        }

    def read(
        self,
        z_a: torch.Tensor,
        cycle: int,
        event_state: dict[str, torch.Tensor] | None,
        *,
        tok_pos: torch.Tensor,
        tok_doc_id: torch.Tensor,
        intervention: MemoryIntervention | None = None,
        return_null_mass: bool = False,
        read_meta: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor | None, float | None]:
        """Vectorized causal rolling-window read `[B, T, E_seq]` with learned null key."""
        if cycle not in self.cycle_to_idx or event_state is None:
            return None, None
        gate_idx = self.cycle_to_idx[cycle]
        close = intervention is not None and intervention.close_gates
        if close and not torch.is_grad_enabled():
            return None, None

        b, t, _ = z_a.shape
        k_hat = event_state["k_hat"]  # [B, E, 4, H_d]
        v_raw = event_state["v_raw"]  # [B, E, 4, H_d]

        meta = (
            read_meta
            if read_meta is not None
            else self.prepare_read_meta(event_state, tok_pos=tok_pos, tok_doc_id=tok_doc_id)
        )
        assert meta is not None
        eligible = meta["eligible"]
        has_any = meta["has_any"]
        any_eligible = meta["any_eligible"]
        if any_eligible is False and not torch.is_grad_enabled():
            return None, None

        q = self.w_q(z_a.to(self.w_q.weight.dtype)).view(b, t, self.n_heads, self.head_dim)
        q = self.q_norm(q).float()  # [B, T, 4, H_d]
        k_null_hat = self.k_norm(self.k_null.float())  # [4, H_d]

        # Scores over events [B, 4, T, E] and null slot [B, 4, T, 1]
        scores = torch.einsum("bthd,behd->bhte", q, k_hat.float()) * self.scale
        log_age = meta["log_age"]  # [B, 1, T, E]
        is_newest = meta["is_newest"]
        slope = self.recency_slope.float()
        newest = self.recency_newest.float()
        if meta["head_mask"] is not None:
            slope = slope * meta["head_mask"]
            newest = newest * meta["head_mask"]
        scores = scores + slope.view(1, self.n_heads, 1, 1) * log_age + newest.view(
            1, self.n_heads, 1, 1
        ) * is_newest
        scores = scores.masked_fill(~eligible.unsqueeze(1), -torch.inf)

        score_null = (
            torch.einsum("bthd,hd->bht", q, k_null_hat).unsqueeze(-1) * self.scale
        )
        all_scores = torch.cat((scores, score_null), dim=-1)  # [B, 4, T, E + 1]
        weights = F.softmax(all_scores, dim=-1)
        evt_weights = weights[..., :-1]  # null value is identically 0
        null_mass = (
            float(weights[..., -1][has_any.unsqueeze(1).expand_as(weights[..., -1])].mean().item())
            if (return_null_mass and bool(has_any.any().item()))
            else None
        )

        read_h = torch.einsum("bhte,behd->bthd", evt_weights, v_raw.float())
        read_flat = read_h.reshape(b, t, self.mem_dim)
        event_out = self.w_o(read_flat.to(self.w_o.weight.dtype)).float()
        event_out = event_out * has_any.unsqueeze(-1).float()
        gate = (
            torch.zeros((), dtype=torch.float32, device=z_a.device)
            if close
            else torch.tanh(self.cycle_gates[gate_idx].float())
        )
        return (gate * event_out).to(z_a.dtype), null_mass


class MemoryCache:
    """Streaming KV cache + per-sequence rolling 64-slot event buffer with snapshot/rewind."""

    def __init__(
        self,
        kv_cache: Trapdoor24KVCache,
        *,
        max_events: int = 64,
        n_heads: int = 4,
        head_dim: int = 16,
        decode_token: Callable[[int], str] | None = None,
        eos_id: int = 1,
    ):
        self.kv = kv_cache
        self.max_events = int(max_events)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.eos_id = int(eos_id)
        self.parsers: list[StreamingMazeEventParser | None] = [
            None if decode_token is None else StreamingMazeEventParser(decode_token, eos_id=eos_id)
            for _ in range(kv_cache.batch_size)
        ]
        # Store causal Sync history per sequence for exact span summary on chunked/rewind decoding
        # alongside the bounded BF16 event KV buffer (16 KiB at B=1, M=64).
        self.h_history: list[list[torch.Tensor]] = [[] for _ in range(kv_cache.batch_size)]
        self.event_k: list[list[torch.Tensor]] = [[] for _ in range(kv_cache.batch_size)]
        self.event_v: list[list[torch.Tensor]] = [[] for _ in range(kv_cache.batch_size)]
        self.event_end_pos: list[list[int]] = [[] for _ in range(kv_cache.batch_size)]
        self.event_doc_id: list[list[int]] = [[] for _ in range(kv_cache.batch_size)]
        self.current_doc_id: list[int] = [0 for _ in range(kv_cache.batch_size)]

    @property
    def batch_size(self) -> int:
        return self.kv.batch_size

    @property
    def max_seq_len(self) -> int:
        return self.kv.max_seq_len

    @property
    def seq_len(self) -> int:
        return self.kv.seq_len

    @seq_len.setter
    def seq_len(self, value: int) -> None:
        self.kv.seq_len = value

    @property
    def n_banks(self) -> int:
        return self.kv.n_banks

    @property
    def latch_bank_idx(self) -> int:
        return self.kv.latch_bank_idx

    def update(self, bank_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        return self.kv.update(bank_idx, k, v, start_pos)

    def persistent_bytes(self) -> int:
        return self.kv.persistent_bytes()

    def event_buffer_bytes(self) -> int:
        # BF16 keys + values for max_events slots per sequence: B * M * 2 * (4 * 16) * 2
        return self.batch_size * self.max_events * 2 * (self.n_heads * self.head_dim) * 2

    def snapshot(self) -> dict[str, Any]:
        return {
            "seq_len": self.kv.seq_len,
            "parsers": [None if p is None else p.snapshot() for p in self.parsers],
            "h_history": [[t.clone() for t in row] for row in self.h_history],
            "event_k": [[t.clone() for t in row] for row in self.event_k],
            "event_v": [[t.clone() for t in row] for row in self.event_v],
            "event_end_pos": copy.deepcopy(self.event_end_pos),
            "event_doc_id": copy.deepcopy(self.event_doc_id),
            "current_doc_id": list(self.current_doc_id),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.kv.seq_len = int(snap["seq_len"])
        for parser, ps in zip(self.parsers, snap["parsers"], strict=True):
            if parser is not None and ps is not None:
                parser.restore(ps)
        self.h_history = [[t.clone() for t in row] for row in snap["h_history"]]
        self.event_k = [[t.clone() for t in row] for row in snap["event_k"]]
        self.event_v = [[t.clone() for t in row] for row in snap["event_v"]]
        self.event_end_pos = copy.deepcopy(snap["event_end_pos"])
        self.event_doc_id = copy.deepcopy(snap["event_doc_id"])
        self.current_doc_id = list(snap["current_doc_id"])

    def ingest_chunk(
        self,
        input_ids: torch.Tensor,
        h_sync: torch.Tensor,
        memory: EpisodicInteractionMemory,
        start_pos: int,
    ) -> tuple[dict[str, torch.Tensor] | None, torch.Tensor]:
        """Update parser and bounded 64-slot event buffer from a chunk and build event tensors."""
        b, t = input_ids.shape
        device = h_sync.device
        tok_doc_ids = torch.zeros((b, t), dtype=torch.long, device=device)

        for bi in range(b):
            toks = input_ids[bi].tolist()
            # Track per-token document IDs and Sync states.
            for ti, tok in enumerate(toks):
                if int(tok) == self.eos_id:
                    self.current_doc_id[bi] += 1
                tok_doc_ids[bi, ti] = self.current_doc_id[bi]
                self.h_history[bi].append(h_sync[bi, ti].detach().float())

            parser = self.parsers[bi]
            if parser is None:
                continue
            new_events = parser.feed(toks)
            if not new_events:
                continue
            h_row = torch.stack(self.h_history[bi], dim=0)
            for ev in new_events:
                o_h = memory._span_summary(h_row, ev.origin_start, ev.origin_end)
                a_h = memory._span_summary(h_row, ev.action_start, ev.action_end)
                out_h = memory._span_summary(h_row, ev.outcome_start, ev.outcome_end)
                b_h = parameter_free_rms(h_row[ev.boundary_pos], memory.rmsnorm_eps)
                k_hat, v_raw = memory.project_event_vectors(o_h, a_h, out_h, b_h)
                self.event_k[bi].append(k_hat.to(dtype=self.kv.k_banks[0].dtype))
                self.event_v[bi].append(v_raw.to(dtype=self.kv.v_banks[0].dtype))
                self.event_end_pos[bi].append(ev.boundary_pos)
                self.event_doc_id[bi].append(ev.doc_id)
                if len(self.event_k[bi]) > self.max_events:
                    self.event_k[bi].pop(0)
                    self.event_v[bi].pop(0)
                    self.event_end_pos[bi].pop(0)
                    self.event_doc_id[bi].pop(0)

        e_max = max((len(row) for row in self.event_k), default=0)
        if e_max == 0:
            return None, tok_doc_ids

        k_buf = torch.zeros(
            (b, e_max, self.n_heads, self.head_dim), dtype=torch.float32, device=device
        )
        v_buf = torch.zeros_like(k_buf)
        valid = torch.zeros((b, e_max), dtype=torch.bool, device=device)
        end_pos = torch.full((b, e_max), 1 << 30, dtype=torch.long, device=device)
        doc_id = torch.full((b, e_max), -1, dtype=torch.long, device=device)
        for bi in range(b):
            n = len(self.event_k[bi])
            if n == 0:
                continue
            k_buf[bi, :n] = torch.stack(self.event_k[bi], dim=0).float()
            v_buf[bi, :n] = torch.stack(self.event_v[bi], dim=0).float()
            valid[bi, :n] = True
            end_pos[bi, :n] = torch.tensor(self.event_end_pos[bi], dtype=torch.long, device=device)
            doc_id[bi, :n] = torch.tensor(self.event_doc_id[bi], dtype=torch.long, device=device)
        return {
            "k_hat": k_buf,
            "v_raw": v_buf,
            "valid": valid,
            "end_pos": end_pos,
            "doc_id": doc_id,
        }, tok_doc_ids


class MantisRaptorMemoryTransformer(MantisRaptorTransformer):
    ARCH = RAPTOR_MEMORY_ARCH

    def __init__(
        self,
        cfg: MantisRaptorMemoryModelConfig,
        kernels: KernelConfig | None = None,
    ):
        super().__init__(cfg, kernels)
        self.episodic_memory = EpisodicInteractionMemory(cfg)

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        decode_token: Callable[[int], str] | None = None,
        **_ignored: Any,
    ) -> MemoryCache:
        kv = super().make_cache(
            batch_size=batch_size, max_seq_len=max_seq_len, dtype=dtype, device=device
        )
        return MemoryCache(
            kv,
            max_events=self.cfg.memory_max_events,
            n_heads=self.cfg.memory_n_heads,
            head_dim=self.cfg.memory_head_dim,
            decode_token=decode_token,
            eos_id=self.cfg.eos_id,
        )

    def param_groups(
        self, weight_decay, *, use_muon=False, muon_weight_decay=0.05, core_lr_mult=1.0
    ):
        groups = super().param_groups(
            weight_decay,
            use_muon=use_muon,
            muon_weight_decay=muon_weight_decay,
            core_lr_mult=core_lr_mult,
        )
        mem = self.episodic_memory
        for params, decay in (
            ([mem.w_q.weight, mem.w_k, mem.w_v, mem.w_o.weight], weight_decay),
            (
                [
                    mem.q_norm.weight,
                    mem.k_norm.weight,
                    mem.k_null,
                    mem.recency_slope,
                    mem.recency_newest,
                    mem.cycle_gates,
                ],
                0.0,
            ),
        ):
            trainable = [p for p in params if p.requires_grad]
            if trainable:
                groups.append(
                    {
                        "params": trainable,
                        "use_muon": False,
                        "weight_decay": decay,
                        "lr_mult": 1.0,
                    }
                )
        return groups

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cycles: int | None = None,
        cache: Trapdoor24KVCache | MemoryCache | None = None,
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
        events: list[list[EventSpan]] | None = None,
        decode_token: Callable[[int], str] | None = None,
        memory_intervention: MemoryIntervention | None = None,
    ) -> tuple[torch.Tensor | None, None, dict[str, Any] | None]:
        # Fast path when no event source is active and no streaming MemoryCache is used.
        has_events = (
            events is not None
            or decode_token is not None
            or isinstance(cache, MemoryCache)
        )
        if not has_events:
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

        b, t = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        end_pos = start_pos + t
        c_req = self.cfg.default_eval_cycles if cycles is None else int(cycles)
        if c_req < 0 or end_pos > self.cfg.max_seq_len or (cache is not None and end_pos > cache.max_seq_len):
            raise ValueError(f"Invalid cycles={c_req} or end_pos={end_pos}")
        if prefix_only and (cache is None or c_req != self.prefix_cycles):
            raise ValueError("prefix_only=True requires a cache and cycles=0")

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
        doc_ids = compute_doc_ids(input_ids, eos_id=self.cfg.eos_id)
        if cache is None and use_intra:
            if input_ids.is_cuda and t >= 128 and use_flex_mask:
                block_mask = self._document_mask(doc_ids)
            else:
                dense_mask = build_intra_doc_dense_mask(doc_ids)

        kv_cache = cache.kv if isinstance(cache, MemoryCache) else cache

        # 1. Prelude + 2. Sync
        e = m.prelude(
            m.tok_emb(input_ids),
            cos,
            sin,
            rmsnorm_backend=rmsnorm_b,
            swiglu_backend=swiglu_b,
            block_mask=block_mask,
            dense_mask=dense_mask,
            cache=kv_cache,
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
                cache=kv_cache,
                bank_idx=1 + r,
                start_pos=start_pos,
            )

        # 3. Causal Memory Latch + Episodic Event Encoding
        k_mem, v_mem = m.latch(h_sync, cos, sin, rmsnorm_backend=rmsnorm_b)
        if kv_cache is not None:
            k_mem_full, v_mem_full = kv_cache.update(
                kv_cache.latch_bank_idx, k_mem, v_mem, start_pos
            )
            kv_cache.seq_len = end_pos
        else:
            k_mem_full, v_mem_full = k_mem, v_mem

        tok_pos = torch.arange(start_pos, end_pos, device=input_ids.device).unsqueeze(0).expand(b, -1)
        if isinstance(cache, MemoryCache):
            event_state, tok_doc_id = cache.ingest_chunk(
                input_ids, h_sync, self.episodic_memory, start_pos
            )
        else:
            batch_events = (
                events
                if events is not None
                else [
                    parse_maze_events(
                        input_ids[bi].tolist(), decode_token, eos_id=self.cfg.eos_id  # type: ignore[arg-type]
                    )
                    for bi in range(b)
                ]
            )
            event_state = self.episodic_memory.encode_sequence_events(
                h_sync, batch_events, intervention=memory_intervention
            )
            tok_doc_id = doc_ids

        if prefix_only:
            return None, None, None

        # 4. Two-Gear Loop with Episodic Memory Reads on active cycles (2, 5, 8)
        lanes = h_sync.unsqueeze(-2) + m.burrow_core.p_lane.to(h_sync.dtype).view(
            1, 1, self.cfg.k_lanes, -1
        )
        first_idx = first_b_ids = None
        null_masses: dict[int, float] = {}
        use_ckpt_a = self.cfg.grad_checkpoint_burrow and self.training and torch.is_grad_enabled()
        use_ckpt_b = (
            (self.cfg.grad_checkpoint_compare or self.cfg.grad_checkpoint_burrow)
            and self.training
            and torch.is_grad_enabled()
        )

        read_meta = self.episodic_memory.prepare_read_meta(
            event_state, tok_pos=tok_pos, tok_doc_id=tok_doc_id
        )

        with self._moe_weight_cache(input_ids.device):
            for cyc in range(1, c_req + 1):
                frozen_for_step = first_idx if (freeze_burrow1_routing and cyc > 1) else None
                read_this_cycle = (
                    cyc in self.episodic_memory.cycle_to_idx and event_state is not None
                )

                def _run_gear_a(st, hs, keys, values, frozen, c_num=cyc, do_mem=read_this_cycle):
                    bc = m.burrow_core
                    m_mat, alpha_a, beta_a, alpha_m, beta_m, gamma = bc.mhc(
                        st, hs, collapse_lanes=collapse_lanes, sinkhorn_backend=sinkhorn_b
                    )
                    u_a = (st.float() * alpha_a.unsqueeze(-1)).sum(dim=-2).to(st.dtype)
                    d_attn = bc._cross_attn(
                        u_a,
                        keys,
                        values,
                        cos,
                        sin,
                        rmsnorm_backend=rmsnorm_b,
                        block_mask=block_mask,
                        dense_mask=dense_mask,
                        is_cached=kv_cache is not None,
                        start_pos=start_pos,
                    )
                    if do_mem:
                        z_a = bc.attn_norm(u_a, rmsnorm_b)
                        evt_delta, nm = self.episodic_memory.read(
                            z_a,
                            c_num,
                            event_state,
                            tok_pos=tok_pos,
                            tok_doc_id=tok_doc_id,
                            intervention=memory_intervention,
                            return_null_mass=return_diagnostics,
                            read_meta=read_meta,
                        )
                        if evt_delta is not None:
                            d_attn = d_attn + evt_delta
                        if nm is not None:
                            null_masses[c_num] = nm
                    sc_fn = get_op("trapdoor_mhc_scatter_combine", mhc_sc_b)  # type: ignore[arg-type]
                    lanes_mid, u_m = sc_fn(st, d_attn, beta_a, alpha_m)
                    z_m = bc.mlp_norm(u_m, rmsnorm_b)
                    d_moe, idx = bc.moe(
                        z_m,
                        u_m - hs,
                        swiglu_backend=swiglu_b,
                        moe_decode_backend=moe_dec_b,
                        frozen_idx=frozen,
                        track_load=False,
                    )
                    mw_fn = get_op("trapdoor_mhc_mix_writeback", mhc_mw_b)  # type: ignore[arg-type]
                    return mw_fn(lanes_mid, m_mat, hs, d_moe, gamma, beta_m), idx

                args = (lanes, h_sync, k_mem_full, v_mem_full, frozen_for_step)
                if use_ckpt_a:
                    lanes, idx = checkpoint(_run_gear_a, *args, use_reentrant=False)
                else:
                    lanes, idx = _run_gear_a(*args)
                if track_load:
                    m.burrow_core.moe.record_load(idx, active_mask)

                run_b = not (gear == "skip" or (gear == "skip_last" and cyc == c_req))
                if run_b:
                    lanes, _, b_ids = self.compare.step(
                        lanes,
                        cycle=cyc,
                        first_ids=first_b_ids,
                        options=compare_options,
                        track_load=track_load,
                        active_mask=active_mask,
                        checkpointed=use_ckpt_b and not return_diagnostics,
                        mode=gear,
                        swiglu_backend=swiglu_b,
                        prep_backend=cmp_prep_b,
                        writeback_backend=cmp_wb_b,
                        decode_backend=cmp_dec_b,
                        return_stats=False,
                    )
                    if b_ids is not None and cyc == 1:
                        first_b_ids = b_ids.detach()
                if cyc == 1:
                    first_idx = idx.detach()

        from models.mantis_turbo.model import exit_boundary

        coda = m.coda
        pooled = self._pool_lanes(lanes)
        eff_norm = self.cfg.exit_normalize if normalize is None else bool(normalize)
        eff_alpha = self.cfg.exit_sync_alpha if alpha is None else float(alpha)
        x = exit_boundary(pooled, h_sync, normalize=eff_norm, alpha=eff_alpha, eps=self.cfg.rmsnorm_eps)
        z = coda.coda_norm(x, rmsnorm_b)
        swiglu_fn = get_op("swiglu", swiglu_b)  # type: ignore[arg-type]
        h_out = m.final_norm(x + coda.w_down(swiglu_fn(coda.w_gate(z), coda.w_up(z))), rmsnorm_b)

        diag: dict[str, Any] | None = None
        if return_diagnostics:
            diag = {
                "cycles": c_req,
                "memory_gate_tanh": {
                    c: float(torch.tanh(self.episodic_memory.cycle_gates[i]).item())
                    for i, c in enumerate(self.episodic_memory.read_cycles)
                },
                "memory_null_mass": null_masses,
            }
        return h_out, None, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        events: list[list[EventSpan]] | None = None,
        decode_token: Callable[[int], str] | None = None,
        memory_intervention: MemoryIntervention | None = None,
        **kwargs: Any,
    ):
        h_out, _, diag = self.forward_hidden(
            input_ids,
            events=events,
            decode_token=decode_token,
            memory_intervention=memory_intervention,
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


def load_from_raptor_donor(
    donor_ckpt_or_path: Path | str | dict[str, Any],
    *,
    max_events: int = 64,
    read_cycles: tuple[int, ...] = (2, 5, 8),
    device: torch.device | str = "cpu",
    kernels: KernelConfig | None = None,
) -> tuple[MantisRaptorMemoryTransformer, dict[str, Any]]:
    """Initialize `MantisRaptorMemoryTransformer` from a `mantis_raptor` Path A EMA donor."""
    ckpt = (
        donor_ckpt_or_path
        if isinstance(donor_ckpt_or_path, dict)
        else torch.load(Path(donor_ckpt_or_path), map_location="cpu", weights_only=False)
    )
    arch = ckpt.get("arch") or ckpt.get("model_config", {}).get("arch")
    if arch != "mantis_raptor":
        raise ValueError(f"Expected mantis_raptor donor checkpoint, got arch={arch!r}")

    donor_cfg = {k: v for k, v in ckpt["model_config"].items() if k != "arch"}
    mem_cfg = MantisRaptorMemoryModelConfig(
        **donor_cfg,
        memory_max_events=max_events,
        memory_read_cycles=read_cycles,
    )
    model = MantisRaptorMemoryTransformer(mem_cfg, kernels).to(device)
    mismatch = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if mismatch.unexpected_keys:
        raise ValueError(f"Unexpected donor keys: {mismatch.unexpected_keys}")
    if any(not k.startswith("episodic_memory.") for k in mismatch.missing_keys):
        raise ValueError(f"Unexpected missing backbone keys: {mismatch.missing_keys}")
    if model.episodic_memory.cycle_gates.abs().max().item() != 0.0:
        raise RuntimeError("Memory cycle gates must start at zero for donor parity")
    return model, ckpt


def fork_raptor_checkpoint(
    donor_path: Path | str,
    out_path: Path | str,
    *,
    max_events: int = 64,
    read_cycles: tuple[int, ...] = (2, 5, 8),
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Fork a `mantis_raptor` Path A EMA checkpoint into a zero-gate `mantis_raptor_memory` checkpoint."""
    donor_path = Path(donor_path)
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite {out_path}")

    donor_ckpt = torch.load(donor_path, map_location="cpu", weights_only=False)
    model, _ = load_from_raptor_donor(
        donor_ckpt, max_events=max_events, read_cycles=read_cycles, device="cpu"
    )
    model.eval()

    parity: dict[str, float] = {}
    if verify_parity:
        from models.mantis_raptor.config import MantisRaptorModelConfig

        donor_cfg = MantisRaptorModelConfig(
            **{k: v for k, v in donor_ckpt["model_config"].items() if k != "arch"}
        )
        donor = MantisRaptorTransformer(donor_cfg).eval()
        donor.load_state_dict(donor_ckpt["model_state_dict"], strict=True)
        gen = torch.Generator(device="cpu").manual_seed(1729)
        probe = torch.randint(2, donor_cfg.vocab_size, (1, min(16, donor_cfg.max_seq_len)), generator=gen)
        with torch.no_grad():
            ref = donor(probe, cycles=donor_cfg.default_eval_cycles)[0]
            got = model(probe, cycles=donor_cfg.default_eval_cycles)[0]
            diff = (got - ref).abs().max().item()
            if diff > 1e-6:
                raise RuntimeError(f"Donor parity failed: max abs diff {diff}")
        parity = {"fp32_max_abs_diff": diff}

    from shared.provenance import CKPT_SCHEMA_VERSION, build_provenance

    payload: dict[str, Any] = {
        "ckpt_schema_version": CKPT_SCHEMA_VERSION,
        "arch": RAPTOR_MEMORY_ARCH,
        "model_config": model.cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "step": int(donor_ckpt.get("step", 0)),
        "tokens_seen": int(donor_ckpt.get("tokens_seen", 0)),
        "donor_path": str(donor_path),
        "donor_arch": "mantis_raptor",
        "is_ema": bool(donor_ckpt.get("is_ema", False)),
        "donor_parity": parity,
        "provenance": build_provenance(
            arch=RAPTOR_MEMORY_ARCH,
            stage="fork/raptor_memory",
            recipe=f"memory_{max_events}slots",
            run_id=out_path.parent.name,
            parent_path=donor_path,
            parent_state=donor_ckpt,
        ),
    }
    for key in ("tokenizer_sha256", "manifest_sha256"):
        if key in donor_ckpt:
            payload[key] = donor_ckpt[key]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return {
        "output": str(out_path),
        "arch": RAPTOR_MEMORY_ARCH,
        "param_count": model.count_parameters(),
        "added_params": model.cfg.memory_param_count(),
        "max_events": max_events,
        "read_cycles": list(read_cycles),
        "donor_parity": parity,
    }
