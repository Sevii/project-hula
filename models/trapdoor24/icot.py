"""Stage 2 Internalized CoT (iCoT / Progressive Step-Dropping) + Burrow-to-Strike Distillation
trainer for Trapdoor Spider, Mantis-Turbo and Kestrel-25M.

3-Phase Curriculum (starting from pretrained `trapdoor24_1B/ckpt_final.pt`):
  - Phase 2A (0% -> phase2a_frac): Explicit compact hop traces (`d=0`) breaking the 50/50 binary
    PrOntoQA saddle point; saves frozen `ckpt_teacher_cot.pt` upon crossing Phase 2A gate.
  - Phase 2B (phase2a_frac -> phase2b_frac): Smooth stochastic hop deletion (`d: 0 -> len(trace)`)
    with Twin A/B lockstep drop depth so Burrow loops (`R_burrow in {8, 12, 16}`) absorb each hop.
  - Phase 2C (phase2b_frac -> 100%): 100% zero-CoT direct strike (`Answer: True` / `Answer: n500`)
    with optional frozen Phase-2A teacher KL logit distillation on the final answer tokens.
  - Continuous Replay (25% of every optimizer step): `lua_exec_pairs`, `lua_exec`, `prose`, `code`
    from `hula_shards/shards_8k/` to preserve the 60.4% zero-CoT Lua VM and language/code retention.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.kestrel25.model import Kestrel25Transformer
from models.mantis_turbo.eval import eval_lua_exec as eval_lua_exec_mantis
from models.mantis_turbo.model import MantisTurboTransformer
from models.trapdoor24.eval import eval_lua_exec
from models.trapdoor24.model import Trapdoor24Transformer
from shared.model_api import MANTIS_ARCHES, RAPTOR_ARCHES, supports_kwarg

ICoTModel = Trapdoor24Transformer | MantisTurboTransformer | Kestrel25Transformer


def _is_mantis(model: Any) -> bool:
    return getattr(model, "ARCH", "") in MANTIS_ARCHES


def _icot_aux_roles(
    xs: torch.Tensor,
    vm: torch.Tensor,
    *,
    pad_id: int,
    roles_override: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Build uint8 role annotations pinning supervised trace/answer starts for role-aware models."""
    if roles_override is not None:
        return roles_override
    roles = torch.full_like(xs, ROLE_PROMPT, dtype=torch.uint8)
    roles = torch.where(xs.eq(pad_id), torch.full_like(roles, ROLE_PAD), roles)
    return torch.where(vm, torch.full_like(roles, ROLE_ANSWER), roles)


def _depth_kw(model: Any, depth: int) -> dict[str, int]:
    return {"cycles": int(depth)} if _is_mantis(model) else {"r_burrow": int(depth)}


@torch.no_grad()
def _gen_asym(model: Any, inp: torch.Tensor, max_new_tokens: int, depth: int, eos_id: int | None) -> torch.Tensor:
    if _is_mantis(model):
        if depth < getattr(model, "prefix_cycles", 0):
            # The zero-cycle control cannot populate Hive's cycle-three snapshot.
            # Recompute the short probe without a cache, keeping its true depth.
            ids = inp
            stop = model.cfg.eos_id if eos_id is None else eos_id
            with torch.amp.autocast(inp.device.type, dtype=torch.bfloat16, enabled=inp.is_cuda):
                for _ in range(max_new_tokens):
                    logits, _, _ = model(ids, cycles=depth)
                    token = logits[:, -1].argmax(dim=-1, keepdim=True)
                    ids = torch.cat((ids, token), dim=1)
                    if token.size(0) == 1 and token.item() == stop:
                        break
            return ids[:, inp.size(1):]
        return model.generate_asymmetric(inp, max_new_tokens=max_new_tokens, cycles_answer=int(depth), eos_id=eos_id)
    return model.generate_asymmetric(inp, max_new_tokens=max_new_tokens, r_burrow_answer=int(depth), eos_id=eos_id)
from scripts.prepare_icot_data import render_icot_target
from shared.data import (
    DEFAULT_UNIFORM_WEIGHTS,
    DomainShardStream,
    PairedDomainShardStream,
    ROLE_ANSWER,
    ROLE_PAD,
    ROLE_PROMPT,
    RoleWeights,
    _compute_row_weights,
    _open_stream,
    resolve_domain_dir,
)
from shared.muon import MuonAdamW
from shared.optim import (
    ModelEMA,
    cosine_lr_at_step,
    save_checkpoint,
    weighted_cross_entropy_sum_and_z_loss,
)
from shared.provenance import build_provenance, sha256_file, verify_parent_tokenizer
from shared.telemetry import GpuMonitor, TelemetryLogger


@dataclass
class Trapdoor24ICoTConfig:
    init_from: str
    tokenizer_path: str
    icot_data_dir: str | None = None
    loop_fuel_jsonl: str | None = None
    loop_fuel_val_jsonl: str | None = None
    loop_fuel_val_per_family: int = 40  # Holdout groups/family when loop_fuel_val_jsonl is omitted
    replay_shards_dir: str | None = None
    lua_exec_val_jsonl: str | None = None
    run_name: str = "trapdoor24_1B_stage2_icot"
    runs_dir: str = "runs/trapdoor24"

    # Schedule (steps & phase boundaries)
    total_steps: int = 3_200
    warmup_steps: int = 120
    phase2a_frac: float = 0.25  # 0..25%: full compact trace (d=0) -> save teacher
    phase2b_frac: float = 0.75  # 25..75%: progressive step-dropping (d: 0 -> L)
    # 75..100%: 100% zero-CoT + optional teacher KL distillation
    phase2a_only: bool = False  # Stop after Phase 2A as a fast go/no-go gate!

    # Microbatch sizes & static padding lengths (fixed shapes -> zero torch.compile thrashing!)
    pq_pairs_per_mb: int = 8  # 8 counterfactual pairs = 16 seqs per PrOntoQA microbatch
    pq_mbs_per_step: int = 2  # 16 pairs/step (32 seqs)
    pq_max_len: int = 288
    ptr_batch_size: int = 12
    ptr_max_len: int = 384
    # Loop-Fuel mode: 3 microbatches x 16 seqs = 48 seqs/step + 1 replay mb (25% replay)
    lf_batch_size: int = 16
    lf_mbs_per_step: int = 3
    lf_max_len: int = 512
    lf_microbatch_tokens: int | None = None  # Split padded rows for backward, preserving the logical batch.
    pack_lf_batches: bool = False  # Pack Loop Fuel rows with intra-doc EOS boundaries to remove padding waste.
    compile_cycle_body: bool = False  # Compile inner Gear B cycle body (state_dict-safe, zero cycle-count recompile).
    balance_mode: str = "uniform"  # "row" follows corpus row quotas, including both twins
    lf_eval_per_family: int = 40
    replay_batch_size: int = 2
    replay_seq_len: int = 2048
    paraphrase_train: bool = False  # 5-template syntactic paraphrasing on train ONLY (dev/test stay sealed!)
    phase2c_anchor_prob: float = 0.0  # Optional fraction of 1-step anchor (d=L-1) in Phase 2C
    # Optional per-family drop schedule overrides (empty dict -> exact M0 behavior for all families!)
    family_drop_overrides: dict[str, dict[str, float]] = field(default_factory=dict)
    save_mid_phase2b_ckpt: bool = False  # Save ckpt_step2000.pt at midpoint of Phase 2B for stage diagnosis
    r_burrow_max_20: bool = False  # Sample R_burrow=20 in Phase 2B/2C for deep 4-5 hop scaling

    # Loss & distillation weights
    w_trace: float = 1.0
    w_answer: float = 4.0
    w_eos: float = 1.0
    z_loss_coeff: float = 1e-4
    kl_coeff: float = 0.5  # Frozen Phase-2A teacher KL distillation in Phase 2C (0.0 = off)
    kl_temp: float = 1.5
    teacher_r_burrow: int = 8
    ctc_coeff: float = 0.0  # Optional Weaver-29M Stage-2 CTC opcode alignment weight (e.g. 0.05)

    # Optimizer (MuonAdamW with gentle post-training LR!)
    optimizer: str = "muon"  # "muon" or "adamw"
    muon_lr: float = 6e-4
    adam_lr: float = 1e-4
    core_lr_mult: float = 0.7
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    muon_weight_decay: float = 0.05
    grad_clip: float = 1.0
    load_balance_eta: float = 5e-4
    use_ema: bool = True
    ema_decay: float = 0.995

    # Eval, logging & runtime
    seed: int = 20261225
    device: str = "cuda"
    compile_model: bool = True
    kernels: str = "torch"
    log_every: int = 20
    eval_every: int = 200
    eval_pq_pairs: int = 100
    eval_ptr_items: int = 60
    eval_lua_items: int = 60

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _encode_icot_parts(
    p_ids: list[int],
    t_ids: list[int],
    a_ids: list[int],
    eos_id: int,
    max_len: int,
    *,
    w_trace: float,
    w_answer: float,
    w_eos: float,
) -> tuple[list[int], list[int], list[float], list[bool], int, int] | None:
    """Build shifted `(x, y, weights, valid_mask, ans_trigger_idx, n_ans_toks)` from token IDs."""
    full = p_ids + t_ids + a_ids + [eos_id]
    if len(full) > max_len + 1 or len(a_ids) == 0 or len(p_ids) == 0:
        return None

    x = full[:-1]
    y = full[1:]
    n = len(x)
    w = [0.0] * n
    valid = [False] * n

    # Position `pos` in y predicts `full[pos + 1]`
    t_start = len(p_ids) - 1
    a_start = len(p_ids) + len(t_ids) - 1
    eos_pos = len(full) - 2

    for pos in range(t_start, a_start):
        w[pos] = w_trace
        valid[pos] = True
    for pos in range(a_start, eos_pos):
        w[pos] = w_answer
        valid[pos] = True
    w[eos_pos] = w_eos
    valid[eos_pos] = True
    return x, y, w, valid, a_start, len(a_ids)


def _encode_icot_example(
    tok: Tokenizer,
    prompt: str,
    trace: list[str],
    answer: str,
    drop_steps: int,
    eos_id: int,
    max_len: int,
    *,
    w_trace: float,
    w_answer: float,
    w_eos: float,
) -> tuple[list[int], list[int], list[float], list[bool], int, int] | None:
    """Encode one iCoT example into `(x, y, weights, valid_mask, ans_trigger_idx, n_ans_toks)`.

    Returns None if total length exceeds `max_len + 1`.
    """
    trace_part, ans_part = render_icot_target(trace, answer, drop_steps)
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    t_ids = tok.encode(trace_part, add_special_tokens=False).ids if trace_part else []
    a_ids = tok.encode(ans_part, add_special_tokens=False).ids
    return _encode_icot_parts(
        p_ids,
        t_ids,
        a_ids,
        eos_id,
        max_len,
        w_trace=w_trace,
        w_answer=w_answer,
        w_eos=w_eos,
    )


def _to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def collate_preencoded_icot_batch(
    encoded: list[tuple[list[int], list[int], list[float], list[bool], int, int] | None],
    *,
    max_len: int,
    eos_id: int,
    pad_id: int,
    device: torch.device,
    pack: bool = False,
    pack_buckets: tuple[int, ...] = (256, 512, 1024),
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[int],
    list[int],
    int,
    bool,
]:
    """Collate pre-encoded iCoT items into padded or intra-doc packed static tensors.

    Returns `(xs, ys, ws, vm, ans_starts, ans_lens, nonpad_tokens, use_intra)`.
    """
    if not pack:
        b = len(encoded)
        xs = torch.full((b, max_len), pad_id, dtype=torch.long)
        ys = torch.full((b, max_len), pad_id, dtype=torch.long)
        ws = torch.zeros((b, max_len), dtype=torch.float32)
        vm = torch.zeros((b, max_len), dtype=torch.bool)
        ans_starts: list[int] = []
        ans_lens: list[int] = []
        nonpad = 0
        for i, enc in enumerate(encoded):
            if enc is None:
                ans_starts.append(0)
                ans_lens.append(0)
                continue
            x, y, w, v, a_start, a_len = enc
            L = len(x)
            xs[i, :L] = torch.tensor(x, dtype=torch.long)
            ys[i, :L] = torch.tensor(y, dtype=torch.long)
            ws[i, :L] = torch.tensor(w, dtype=torch.float32)
            vm[i, :L] = torch.tensor(v, dtype=torch.bool)
            ans_starts.append(a_start)
            ans_lens.append(a_len)
            nonpad += L
        return (
            _to_device(xs, device),
            _to_device(ys, device),
            _to_device(ws, device),
            _to_device(vm, device),
            ans_starts,
            ans_lens,
            nonpad,
            False,
        )

    valid_items = [e for e in encoded if e is not None]
    if not valid_items:
        return collate_preencoded_icot_batch(
            encoded, max_len=max_len, eos_id=eos_id, pad_id=pad_id, device=device, pack=False
        )

    # First-fit greedy packing preserving input order (and therefore twin adjacency!).
    # Each non-final document in a packed row is followed by a single zero-weight `eos_id`
    # separator so `compute_doc_ids(xs, eos_id=eos_id)` strictly isolates every document.
    pack_cap = max(max_len, max(pack_buckets))
    rows: list[list[tuple[list[int], list[int], list[float], list[bool], int, int]]] = []
    row_lens: list[int] = []
    for item in valid_items:
        item_len = len(item[0])
        placed = False
        for ri, cur_len in enumerate(row_lens):
            # Need 1 separator token between the previous doc and this doc.
            if cur_len + 1 + item_len <= pack_cap:
                rows[ri].append(item)
                row_lens[ri] = cur_len + 1 + item_len
                placed = True
                break
        if not placed:
            rows.append([item])
            row_lens.append(item_len)

    max_row_len = max(row_lens)
    pad_to = pack_cap
    for bkt in sorted(pack_buckets):
        if bkt >= max_row_len:
            pad_to = bkt
            break

    n_rows = len(rows)
    xs = torch.full((n_rows, pad_to), pad_id, dtype=torch.long)
    ys = torch.full((n_rows, pad_to), pad_id, dtype=torch.long)
    ws = torch.zeros((n_rows, pad_to), dtype=torch.float32)
    vm = torch.zeros((n_rows, pad_to), dtype=torch.bool)
    nonpad = 0
    for ri, docs in enumerate(rows):
        pos = 0
        for di, (x, y, w, v, _a_start, _a_len) in enumerate(docs):
            L = len(x)
            xs[ri, pos : pos + L] = torch.tensor(x, dtype=torch.long)
            ys[ri, pos : pos + L] = torch.tensor(y, dtype=torch.long)
            ws[ri, pos : pos + L] = torch.tensor(w, dtype=torch.float32)
            vm[ri, pos : pos + L] = torch.tensor(v, dtype=torch.bool)
            pos += L
            nonpad += L
            if di + 1 < len(docs):
                # Document boundary token: belongs to doc `di` under `compute_doc_ids`, zero loss.
                xs[ri, pos] = eos_id
                pos += 1
                nonpad += 1
            elif pos < pad_to:
                # Terminate final doc before padding so padding also gets a distinct doc ID.
                xs[ri, pos] = eos_id
                pos += 1
    return (
        _to_device(xs, device),
        _to_device(ys, device),
        _to_device(ws, device),
        _to_device(vm, device),
        [],
        [],
        nonpad,
        True,
    )


def collate_icot_batch(
    tok: Tokenizer,
    items: list[tuple[str, list[str], str, int]],
    *,
    max_len: int,
    eos_id: int,
    pad_id: int,
    w_trace: float,
    w_answer: float,
    w_eos: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Right-pad a batch of `(prompt, trace, answer, drop_steps)` to static `max_len`."""
    encoded = [
        _encode_icot_example(
            tok,
            prompt,
            trace,
            answer,
            drop_steps,
            eos_id,
            max_len,
            w_trace=w_trace,
            w_answer=w_answer,
            w_eos=w_eos,
        )
        for prompt, trace, answer, drop_steps in items
    ]
    xs, ys, ws, vm, ans_starts, ans_lens, _, _ = collate_preencoded_icot_batch(
        encoded,
        max_len=max_len,
        eos_id=eos_id,
        pad_id=pad_id,
        device=device,
        pack=False,
    )
    return xs, ys, ws, vm, ans_starts, ans_lens


_EVERY_RULE_RE = re.compile(r"\bEvery ([a-z]+) is ([^.]+)\.")


def _indef_article(noun: str) -> str:
    return f"an {noun}" if noun and noun[0] in "aeiou" else f"a {noun}"


def paraphrase_prontoqa_prompt(prompt: str, template_idx: int) -> str:
    """Paraphrase `Every X is P.` rules into 5 diverse syntactic forms (strictly disjoint from
    sealed `dev` `Each ...` and sealed `test_in_range`/`test_depth` `If someone ..., then they are ...`)."""
    t = int(template_idx) % 5
    if t == 0:
        return prompt

    def _repl(m: re.Match[str]) -> str:
        x = m.group(1)
        pred = m.group(2)
        ax = _indef_article(x)
        if t == 1:
            return f"Whoever is {ax} is also {pred}."
        if t == 2:
            return f"When an individual is {ax}, it is {pred}."
        if t == 3:
            return f"Anything that is {ax} must be {pred}."
        return f"Being {ax} means being {pred}."

    return _EVERY_RULE_RE.sub(_repl, prompt)


def sample_drop_steps(
    trace_len: int,
    step: int,
    p2a_end: int,
    p2b_end: int,
    rng: random.Random,
    *,
    phase2c_anchor_prob: float = 0.0,
    total_steps: int | None = None,
    override: dict[str, float] | None = None,
) -> int:
    """Smooth 3-phase iCoT step-dropping schedule (shared identically by Twin A and Twin B)."""
    if trace_len <= 0:
        return 0
    if override:
        tot = total_steps if total_steps is not None else max(p2b_end + 1, round(p2b_end / 0.75))
        fam_p2a = (
            max(1, round(tot * float(override["phase2a_frac"])))
            if "phase2a_frac" in override
            else p2a_end
        )
        fam_p2b = (
            max(fam_p2a + 1, round(tot * float(override["phase2b_frac"])))
            if "phase2b_frac" in override
            else p2b_end
        )
        if step < fam_p2a:
            return 0
        if step >= fam_p2b:
            p_start = float(override.get("full_trace_prob_2c_start", 0.0))
            p_end = float(override.get("full_trace_prob_2c_end", p_start))
            v = min(1.0, max(0.0, (step - fam_p2b) / float(max(1, tot - fam_p2b))))
            p_full = p_start + v * (p_end - p_start)
            if p_full > 0.0 and rng.random() < p_full:
                return 0
            return trace_len
        p_full_2b = float(override.get("full_trace_prob_2b", 0.0))
        if p_full_2b > 0.0 and rng.random() < p_full_2b:
            return 0
        u = (step - fam_p2a) / float(max(1, fam_p2b - fam_p2a))
        mu = u * trace_len
        base = round(mu)
        jitter = rng.choice((-1, 0, 0, 1))
        return max(0, min(trace_len, base + jitter))
    if step < p2a_end:
        return 0
    if step >= p2b_end:
        if phase2c_anchor_prob > 0.0 and trace_len >= 2 and rng.random() < phase2c_anchor_prob:
            return trace_len - 1
        return trace_len
    u = (step - p2a_end) / float(max(1, p2b_end - p2a_end))
    mu = u * trace_len
    base = round(mu)
    jitter = rng.choice((-1, 0, 0, 1))
    return max(0, min(trace_len, base + jitter))


def _sample_r_burrow(
    step: int,
    p2a_end: int,
    p2b_end: int,
    rng: random.Random,
    *,
    allow_r20: bool = False,
    is_mantis: bool = False,
) -> int:
    if is_mantis:
        # Compute-matched Mantis-Turbo cycles paired with Trapdoor {8, 12, 16, 20} -> {6, 9, 12, 15}
        if step < p2a_end:
            return rng.choice((6, 9))
        r = rng.random()
        if allow_r20:
            if step < p2b_end:
                return 6 if r < 0.15 else (9 if r < 0.60 else (12 if r < 0.85 else 15))
            return 6 if r < 0.10 else (9 if r < 0.50 else (12 if r < 0.80 else 15))
        if step < p2b_end:
            return 6 if r < 0.20 else (9 if r < 0.70 else 12)
        return 6 if r < 0.15 else (9 if r < 0.65 else 12)
    if step < p2a_end:
        return rng.choice((8, 12))
    r = rng.random()
    if allow_r20:
        if step < p2b_end:
            if r < 0.15:
                return 8
            if r < 0.60:
                return 12
            if r < 0.85:
                return 16
            return 20
        if r < 0.10:
            return 8
        if r < 0.50:
            return 12
        if r < 0.80:
            return 16
        return 20
    if step < p2b_end:
        if r < 0.20:
            return 8
        if r < 0.70:
            return 12
        return 16
    if r < 0.15:
        return 8
    if r < 0.65:
        return 12
    return 16


class ReplayMixer:
    """Alternates replay microbatches from `shards_8k` (`lua_exec_pairs`, `lua_exec`, `synth`, `prose`, `code`)."""

    def __init__(self, shards_dir: Path, seq_len: int, batch_size: int, seed: int) -> None:
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.streams: list[tuple[str, DomainShardStream | PairedDomainShardStream, RoleWeights, bool]] = []
        # 40% lua_exec replay + 20% synth replay + 40% prose/code LM replay
        candidates: list[tuple[str, RoleWeights, bool]] = [
            ("lua_exec_pairs", RoleWeights(0.25, 6.0, 1.0), True),
            ("lua_exec", RoleWeights(0.25, 6.0, 1.0), True),
            ("synth", RoleWeights(0.25, 6.0, 1.0), True),
            ("prose", DEFAULT_UNIFORM_WEIGHTS, False),
            ("code", DEFAULT_UNIFORM_WEIGHTS, False),
        ]
        for idx, (dom, rw, use_intra) in enumerate(candidates):
            dom_dir = resolve_domain_dir(shards_dir, dom, seq_len, prefer_binpack=True)
            if not dom_dir.exists():
                continue
            try:
                st = _open_stream(
                    dom_dir,
                    split="train",
                    seq_len=seq_len,
                    start_token_offset=0,
                    shuffle_seed=seed + 31 * idx,
                )
                self.streams.append((dom, st, rw, use_intra))
            except FileNotFoundError:
                continue
        self.cursor = 0
        self.last_roles: torch.Tensor | None = None

    def available(self) -> bool:
        return len(self.streams) > 0

    def next_microbatch(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, str]:
        dom, st, rw, use_intra = self.streams[self.cursor % len(self.streams)]
        self.cursor += 1
        xs, ys, ws, vms, rs = [], [], [], [], []
        if isinstance(st, PairedDomainShardStream):
            n_pairs = max(1, self.batch_size // 2)
            for _ in range(n_pairs):
                (xa, ya, ra), (xb, yb, rb) = st.next_pair_with_roles()
                for x, y, r in ((xa, ya, ra), (xb, yb, rb)):
                    w, _, v = _compute_row_weights(x, y, r, rw, st.eos_id, st.pad_id, mask_eos_transitions=True)
                    xs.append(x); ys.append(y); ws.append(w); vms.append(v); rs.append(r)
        else:
            for _ in range(self.batch_size):
                x, y, r = st.next_sequence_with_roles()
                w, _, v = _compute_row_weights(x, y, r, rw, st.eos_id, st.pad_id, mask_eos_transitions=True)
                xs.append(x); ys.append(y); ws.append(w); vms.append(v); rs.append(r)

        if all(r is not None for r in rs[: self.batch_size]):
            self.last_roles = _to_device(torch.from_numpy(np.stack(rs[: self.batch_size])), device)
        else:
            self.last_roles = None

        return (
            _to_device(torch.from_numpy(np.stack(xs[: self.batch_size])), device),
            _to_device(torch.from_numpy(np.stack(ys[: self.batch_size])), device),
            _to_device(torch.from_numpy(np.stack(ws[: self.batch_size])), device),
            _to_device(torch.from_numpy(np.stack(vms[: self.batch_size])), device),
            use_intra,
            dom,
        )


# Compact static bucket lengths for Loop-Fuel microbatches (512 for pilot/bridge; +1024 for release_v1)
LOOP_FUEL_BUCKETS: tuple[int, ...] = (128, 192, 288, 512, 1024)

# Measured per-family full-trace generation caps (from audit.json max_target_with_eos + safety margin)
LOOP_FUEL_TRACE_MAX_TOKS: dict[str, int] = {
    "bool_expr_tree": 224,  # bridge validation needs 201 tokens including EOS
    "lua_exec_trace": 64,
    "word_math_steps": 48,
    "pointer_chasing_trace": 40,
    "syllogism_multi_template": 32,
    "state_automata": 64,
    "entity_tracking_swaps": 48,
    "order_constraints": 40,
    "lua_plan_to_code": 112,
    "code_trace_to_output": 36,
}

# Families whose direct zero-CoT answer is multi-token/multi-line code rather than a single scalar token
LOOP_FUEL_MULTILINE_FAMILIES: frozenset[str] = frozenset({"lua_plan_to_code"})


def _loop_fuel_sides(record: dict[str, Any]) -> list[dict[str, Any]]:
    if "a" in record and "b" in record:
        return [record["a"], record["b"]]
    return [record]


def _loop_fuel_lengths(tok: Tokenizer, record: dict[str, Any], drop_steps: int) -> list[int]:
    """Segmented lengths including EOS, matching the data audit at the chosen drop depth."""
    lengths = []
    for side in _loop_fuel_sides(record):
        trace_part, ans_part = render_icot_target(side["trace"], side["answer"], drop_steps)
        n_tok = (
            len(tok.encode(side["prompt"], add_special_tokens=False).ids)
            + (len(tok.encode(trace_part, add_special_tokens=False).ids) if trace_part else 0)
            + len(tok.encode(ans_part, add_special_tokens=False).ids)
            + 1
        )
        lengths.append(n_tok)
    return lengths


def _bucket_for_len(seq_len_with_eos: int, buckets: tuple[int, ...] = LOOP_FUEL_BUCKETS) -> int:
    """Return smallest static bucket `b` such that `x` length (`seq_len_with_eos - 1`) fits in `b`."""
    need_x = max(1, seq_len_with_eos - 1)
    for b in buckets:
        if b >= need_x:
            return b
    return buckets[-1]


class LoopFuelBatchSampler:
    """Pair-safe, static-bucketed sampler over single + paired Loop-Fuel records across families.

    Guarantees:
      1. Oversized or malformed groups are rejected up front at load time (never silently zeroed).
      2. Paired records always share the exact same `drop_steps` `d` and land in adjacent rows
         `(2j, 2j+1)` of the same microbatch, routed to the bucket fitting the longer twin.
      3. Uniform pilot sampling or row-proportional exposure across families and buckets.
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        tok: Tokenizer,
        *,
        max_len: int = 512,
        buckets: tuple[int, ...] = LOOP_FUEL_BUCKETS,
        seed: int = 20261225,
        balance_mode: str = "uniform",
    ) -> None:
        if balance_mode not in ("uniform", "row"):
            raise ValueError(f"Unknown balance mode: {balance_mode}")
        self.balance_mode = balance_mode
        self.tok = tok
        self.max_len = max_len
        self.buckets = tuple(b for b in buckets if b <= max_len) or (max_len,)
        self.rng = random.Random(seed)
        self.rejected_count = 0

        # Group validated records by (family, static_full_bucket) while keeping pairs & singles separated
        self.by_family: dict[str, list[tuple[dict[str, Any], int]]] = {}
        for rec in records:
            sides = _loop_fuel_sides(rec)
            # Validate both d=0 (full trace) and d=L (direct) before admitting group
            valid_group = True
            full_len = 0
            for s in sides:
                p_ids = tok.encode(s["prompt"], add_special_tokens=False).ids
                a_ids = tok.encode(s["answer"], add_special_tokens=False).ids
                if not p_ids or not a_ids:
                    valid_group = False
                    break
                trace_part, ans_part = render_icot_target(s["trace"], s["answer"], 0)
                t_ids = tok.encode(trace_part, add_special_tokens=False).ids if trace_part else []
                a0_ids = tok.encode(ans_part, add_special_tokens=False).ids
                n_full = len(p_ids) + len(t_ids) + len(a0_ids) + 1
                n_dir = len(p_ids) + len(a_ids) + 1
                if n_full > max_len + 1 or n_dir > max_len + 1 or not a0_ids:
                    valid_group = False
                    break
                full_len = max(full_len, n_full)
            if not valid_group:
                self.rejected_count += 1
                continue
            fam = str(rec["family"])
            self.by_family.setdefault(fam, []).append((rec, full_len))

        self.families = sorted(self.by_family.keys())
        if not self.families:
            raise ValueError("LoopFuelBatchSampler received zero valid records")

        # Pre-partition each family into (bucket -> list[record]) for high packing density
        self.fam_buckets: dict[str, dict[int, list[dict[str, Any]]]] = {}
        self.fam_singles: dict[str, dict[int, list[dict[str, Any]]]] = {}
        self.cursors: dict[tuple[str, int], int] = {}
        self.single_cursors: dict[tuple[str, int], int] = {}
        self.bucket_rows: dict[tuple[str, int, bool], int] = {}
        for fam in self.families:
            bmap: dict[int, list[dict[str, Any]]] = {}
            smap: dict[int, list[dict[str, Any]]] = {}
            for rec, flen in self.by_family[fam]:
                b = _bucket_for_len(flen, self.buckets)
                paired = len(_loop_fuel_sides(rec)) == 2
                key = fam, b, paired
                self.bucket_rows[key] = self.bucket_rows.get(key, 0) + (2 if paired else 1)
                if paired or self.balance_mode == "uniform":
                    bmap.setdefault(b, []).append(rec)
                if not paired:
                    smap.setdefault(b, []).append(rec)
            for b, lst in bmap.items():
                self.rng.shuffle(lst)
                self.cursors[(fam, b)] = 0
            for b, lst in smap.items():
                self.rng.shuffle(lst)
                self.single_cursors[(fam, b)] = 0
            self.fam_buckets[fam] = bmap
            self.fam_singles[fam] = smap

        self.fam_cursor = 0
        self.drawn_rows = dict.fromkeys(self.bucket_rows, 0)
        self.row_counts: dict[str, int] = {f: 0 for f in self.families}
        self.token_counts: dict[str, int] = {f: 0 for f in self.families}
        self.padded_counts = dict.fromkeys(self.families, 0)
        self.drop_totals = dict.fromkeys(self.families, 0.0)

    def window_metrics(self) -> dict[str, dict[str, float]]:
        """Report and reset the current logging window. Replay is excluded."""
        def shares(counts):
            total = max(1, sum(counts.values()))
            return {f: n / total for f, n in counts.items()}

        metrics = {
            "lf_row_share": shares(self.row_counts),
            "lf_token_share": shares(self.token_counts),
            "lf_padded_token_share": shares(self.padded_counts),
            "lf_drop_frac": {f: self.drop_totals[f] / max(1, n) for f, n in self.row_counts.items()},
        }
        for f in self.families:
            self.row_counts[f] = self.token_counts[f] = self.padded_counts[f] = 0
            self.drop_totals[f] = 0.0
        return metrics

    def _next_from_bucket(self, fam: str, bucket: int) -> dict[str, Any]:
        lst = self.fam_buckets[fam][bucket]
        cur = self.cursors[(fam, bucket)]
        if cur >= len(lst):
            self.rng.shuffle(lst)
            cur = 0
        rec = lst[cur]
        self.cursors[(fam, bucket)] = cur + 1
        return rec

    def _next_single_for_bucket(self, fam: str, bucket: int) -> dict[str, Any] | None:
        smap = self.fam_singles[fam]
        lst = smap.get(bucket)
        if not lst:
            # Fallback to any smaller bucket's single in the same family
            for b in sorted(smap.keys()):
                if b <= bucket and smap[b]:
                    lst = smap[b]
                    bucket = b
                    break
        if not lst:
            return None
        cur = self.single_cursors[(fam, bucket)]
        if cur >= len(lst):
            self.rng.shuffle(lst)
            cur = 0
        rec = lst[cur]
        self.single_cursors[(fam, bucket)] = cur + 1
        return rec

    def sample_encoded_microbatch(
        self,
        batch_size: int,
        step: int,
        p2a_end: int,
        p2b_end: int,
        *,
        eos_id: int,
        w_trace: float,
        w_answer: float,
        w_eos: float,
        phase2c_anchor_prob: float = 0.0,
        total_steps: int | None = None,
        family_drop_overrides: dict[str, dict[str, float]] | None = None,
    ) -> tuple[
        list[tuple[list[int], list[int], list[float], list[bool], int, int] | None],
        list[tuple[str, list[str], str, int]],
        int,
        str,
        list[float],
    ]:
        """Single-pass tokenization variant of `sample_microbatch` avoiding duplicate encodes."""
        if self.balance_mode == "row" and (batch_size < 2 or batch_size % 2):
            raise ValueError("Row sampling requires a positive even batch size for paired groups")
        if self.balance_mode == "row":
            fam, bucket, paired = min(
                self.bucket_rows,
                key=lambda k: (self.drawn_rows[k] + batch_size / 2) / self.bucket_rows[k],
            )
        else:
            paired = True
            fam = self.families[self.fam_cursor % len(self.families)]
            self.fam_cursor += 1
            bmap = self.fam_buckets[fam]
            b_keys = sorted(bmap.keys())
            weights = [len(bmap[b]) for b in b_keys]
            bucket = self.rng.choices(b_keys, weights=weights, k=1)[0]

        target_bs = max(2, (batch_size // 2) & ~1) if bucket > 512 else batch_size

        raw_parts: list[tuple[list[int], list[int], list[int]]] = []
        items: list[tuple[str, list[str], str, int]] = []
        drop_fracs: list[float] = []
        max_actual_len = 0

        while len(items) < target_bs:
            remaining = target_bs - len(items)
            if not paired or remaining == 1:
                single = self._next_single_for_bucket(fam, bucket)
                if single is None:
                    break
                rec = single
            else:
                rec = self._next_from_bucket(fam, bucket)

            sides = _loop_fuel_sides(rec)
            if len(sides) > remaining:
                continue
            tlen = len(sides[0]["trace"])
            d = sample_drop_steps(
                tlen,
                step,
                p2a_end,
                p2b_end,
                self.rng,
                phase2c_anchor_prob=phase2c_anchor_prob,
                total_steps=total_steps,
                override=(family_drop_overrides or {}).get(fam),
            )
            drop_fracs.append(d / max(1, tlen))
            for s in sides:
                trace_part, ans_part = render_icot_target(s["trace"], s["answer"], d)
                p_ids = self.tok.encode(s["prompt"], add_special_tokens=False).ids
                t_ids = self.tok.encode(trace_part, add_special_tokens=False).ids if trace_part else []
                a_ids = self.tok.encode(ans_part, add_special_tokens=False).ids
                n_tok = len(p_ids) + len(t_ids) + len(a_ids) + 1
                max_actual_len = max(max_actual_len, n_tok)
                self.token_counts[fam] += n_tok
                raw_parts.append((p_ids, t_ids, a_ids))
                items.append((s["prompt"], s["trace"], s["answer"], d))
            self.drop_totals[fam] += len(sides) * drop_fracs[-1]

        pad_len = _bucket_for_len(max_actual_len, self.buckets)
        encoded = [
            _encode_icot_parts(
                p_ids,
                t_ids,
                a_ids,
                eos_id,
                pad_len,
                w_trace=w_trace,
                w_answer=w_answer,
                w_eos=w_eos,
            )
            for p_ids, t_ids, a_ids in raw_parts
        ]
        if self.balance_mode == "row":
            self.drawn_rows[fam, bucket, paired] += len(items)
        self.row_counts[fam] += len(items)
        self.padded_counts[fam] += len(items) * pad_len
        return encoded, items, pad_len, fam, drop_fracs

    def sample_microbatch(
        self,
        batch_size: int,
        step: int,
        p2a_end: int,
        p2b_end: int,
        *,
        phase2c_anchor_prob: float = 0.0,
        total_steps: int | None = None,
        family_drop_overrides: dict[str, dict[str, float]] | None = None,
    ) -> tuple[list[tuple[str, list[str], str, int]], int, str, list[float]]:
        """Sample a pair-safe microbatch of `<= batch_size` rows from one family & static bucket.

        Returns `(items, static_pad_len, family, drop_fracs)`.
        """
        if self.balance_mode == "row" and (batch_size < 2 or batch_size % 2):
            raise ValueError("Row sampling requires a positive even batch size for paired groups")
        if self.balance_mode == "row":
            # Interleave by fractional epoch at the next batch midpoint. Keep
            # singles on one cursor so a filler cannot repeat a row mid-epoch.
            fam, bucket, paired = min(
                self.bucket_rows,
                key=lambda k: (self.drawn_rows[k] + batch_size / 2) / self.bucket_rows[k],
            )
        else:
            paired = True  # The pilot mixes singles and pairs in its main cursor.
            fam = self.families[self.fam_cursor % len(self.families)]
            self.fam_cursor += 1
            bmap = self.fam_buckets[fam]
            b_keys = sorted(bmap.keys())
            weights = [len(bmap[b]) for b in b_keys]
            bucket = self.rng.choices(b_keys, weights=weights, k=1)[0]

        # Halve effective batch size for 1024-token long-context buckets so peak VRAM stays <= 512-bucket levels
        target_bs = max(2, (batch_size // 2) & ~1) if bucket > 512 else batch_size

        items: list[tuple[str, list[str], str, int]] = []
        drop_fracs: list[float] = []
        max_actual_len = 0

        while len(items) < target_bs:
            remaining = target_bs - len(items)
            if not paired or remaining == 1:
                single = self._next_single_for_bucket(fam, bucket)
                if single is None:
                    break  # Pure-pair family (e.g. syllogism) with odd batch_size: never split a pair!
                rec = single
            else:
                rec = self._next_from_bucket(fam, bucket)

            sides = _loop_fuel_sides(rec)
            if len(sides) > remaining:
                continue
            tlen = len(sides[0]["trace"])
            d = sample_drop_steps(
                tlen,
                step,
                p2a_end,
                p2b_end,
                self.rng,
                phase2c_anchor_prob=phase2c_anchor_prob,
                total_steps=total_steps,
                override=(family_drop_overrides or {}).get(fam),
            )
            drop_fracs.append(d / max(1, tlen))
            lengths = _loop_fuel_lengths(self.tok, rec, d)
            max_actual_len = max(max_actual_len, *lengths)
            self.token_counts[fam] += sum(lengths)
            self.drop_totals[fam] += len(sides) * drop_fracs[-1]
            for s in sides:
                items.append((s["prompt"], s["trace"], s["answer"], d))

        pad_len = _bucket_for_len(max_actual_len, self.buckets)
        if self.balance_mode == "row":
            self.drawn_rows[fam, bucket, paired] += len(items)
        self.row_counts[fam] += len(items)
        self.padded_counts[fam] += len(items) * pad_len
        return items, pad_len, fam, drop_fracs


def split_loop_fuel_train_val(
    records: list[dict[str, Any]],
    val_per_family: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Deterministically split out `val_per_family` groups per family with zero ID overlap."""
    rng = random.Random(seed)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_fam.setdefault(str(rec["family"]), []).append(rec)

    train_out: list[dict[str, Any]] = []
    val_by_fam: dict[str, list[dict[str, Any]]] = {}
    for fam in sorted(by_fam.keys()):
        grp = list(by_fam[fam])
        rng.shuffle(grp)
        n_val = min(val_per_family, max(0, len(grp) // 5))
        val_by_fam[fam] = grp[:n_val]
        train_out.extend(grp[n_val:])
    return train_out, val_by_fam


def load_loop_fuel_val(path: Path, train: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Require a complete, disjoint explicit holdout. Never fall back to a training slice."""
    by_family: dict[str, list[dict[str, Any]]] = {}
    prompts: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            by_family.setdefault(record["family"], []).append(record)
            for side in _loop_fuel_sides(record):
                if side["prompt"] in prompts:
                    raise ValueError("Duplicate Loop-Fuel validation prompt")
                prompts.add(side["prompt"])
    if not by_family or set(by_family) != {r["family"] for r in train}:
        raise ValueError("Loop-Fuel validation families differ from training")
    if any(side["prompt"] in prompts for rec in train for side in _loop_fuel_sides(rec)):
        raise ValueError("Loop-Fuel validation overlaps training")
    return by_family


@torch.no_grad()
def eval_loop_fuel_families(
    model: ICoTModel,
    tok: Tokenizer,
    val_by_fam: dict[str, list[dict[str, Any]]],
    *,
    r_burrow: int,
    max_per_family: int,
    device: torch.device,
    allow_trace: bool,
) -> dict[str, dict[str, float]]:
    """Evaluate per-family accuracy (row accuracy + paired accuracy for paired groups)."""
    eos_id = tok.token_to_id("<|eos|>")
    out: dict[str, dict[str, float]] = {}
    for fam in sorted(val_by_fam.keys()):
        groups = val_by_fam[fam][:max_per_family]
        is_multiline = fam in LOOP_FUEL_MULTILINE_FAMILIES
        max_toks = LOOP_FUEL_TRACE_MAX_TOKS.get(fam, 64) if (allow_trace or is_multiline) else 8
        row_ok = 0
        row_tot = 0
        pair_ok = 0
        pair_tot = 0
        for rec in groups:
            sides = _loop_fuel_sides(rec)
            hits = 0
            for s in sides:
                ids = tok.encode(s["prompt"], add_special_tokens=False).ids
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                gen = _gen_asym(model, inp, max_toks, r_burrow, eos_id)
                raw = tok.decode(gen[0].tolist(), skip_special_tokens=True)
                if is_multiline:
                    stripped = raw.strip()
                    if allow_trace:
                        got = stripped.rsplit("|", 1)[-1].strip() if "|" in stripped else stripped
                    else:
                        got = "" if ("->" in stripped or "|" in stripped) else stripped
                elif allow_trace:
                    got = _parse_final_answer_token(raw)
                else:
                    stripped = raw.strip()
                    got = "" if ("->" in stripped or "|" in stripped) else (stripped.split()[0] if stripped.split() else "")
                if got == s["answer"].strip():
                    row_ok += 1
                    hits += 1
                row_tot += 1
            if len(sides) == 2:
                pair_tot += 1
                if hits == 2:
                    pair_ok += 1
        res: dict[str, float] = {"row_acc": row_ok / max(1, row_tot), "n_rows": float(row_tot)}
        if pair_tot > 0:
            res["paired_acc"] = pair_ok / max(1, pair_tot)
            res["n_pairs"] = float(pair_tot)
        out[fam] = res
    return out


def _parse_final_answer_token(text: str) -> str:
    """Parse final answer after `|` if a trace was emitted, else first whitespace token."""
    s = text.strip()
    if "|" in s:
        s = s.rsplit("|", 1)[-1].strip()
    parts = s.split()
    return parts[0] if parts else ""


@torch.no_grad()
def eval_prontoqa_icot(
    model: ICoTModel,
    tok: Tokenizer,
    pairs: list[dict[str, Any]],
    *,
    r_burrow: int,
    max_pairs: int,
    device: torch.device,
    allow_trace: bool,
) -> dict[str, Any]:
    """Score PrOntoQA complete-pair accuracy: either allowing trace (`allow_trace=True`) or STRICT zero-CoT."""
    eos_id = tok.token_to_id("<|eos|>")
    sub = pairs[:max_pairs]
    both_ok = 0
    single_ok = 0
    by_hop: dict[int, list[int]] = {}
    max_toks = 32 if allow_trace else 4

    for row in sub:
        hop = int(row["hops"])
        pair_hits = 0
        for side in ("a", "b"):
            ids = tok.encode(row[side]["prompt"], add_special_tokens=False).ids
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            gen = _gen_asym(model, inp, max_toks, r_burrow, eos_id)
            raw = tok.decode(gen[0].tolist(), skip_special_tokens=True)
            if allow_trace:
                got = _parse_final_answer_token(raw)
            else:
                # Strict zero-CoT: the VERY FIRST token/word must be the answer (no `->` or `|`!)
                s = raw.strip()
                got = "" if ("->" in s or "|" in s) else (s.split()[0] if s.split() else "")
            expected = row[side]["answer"].strip()
            if got == expected:
                single_ok += 1
                pair_hits += 1
        ok_p = int(pair_hits == 2)
        both_ok += ok_p
        by_hop.setdefault(hop, []).append(ok_p)

    return {
        "n_pairs": len(sub),
        "paired_acc": both_ok / max(1, len(sub)),
        "single_acc": single_ok / max(1, 2 * len(sub)),
        "paired_by_hop": {str(h): sum(v) / max(1, len(v)) for h, v in sorted(by_hop.items())},
    }


@torch.no_grad()
def eval_pointer_icot(
    model: ICoTModel,
    tok: Tokenizer,
    rows: list[dict[str, Any]],
    *,
    r_burrow: int,
    max_items: int,
    device: torch.device,
    allow_trace: bool,
) -> float:
    eos_id = tok.token_to_id("<|eos|>")
    sub = rows[:max_items]
    hits = 0
    max_toks = 40 if allow_trace else 8
    for row in sub:
        ids = tok.encode(row["prompt"], add_special_tokens=False).ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = _gen_asym(model, inp, max_toks, r_burrow, eos_id)
        raw = tok.decode(gen[0].tolist(), skip_special_tokens=True)
        if allow_trace:
            got = _parse_final_answer_token(raw)
        else:
            s = raw.strip()
            got = "" if ("->" in s or "|" in s) else (s.split()[0] if s.split() else "")
        if got == row["answer"].strip():
            hits += 1
    return hits / max(1, len(sub))


def _compute_teacher_kl(
    student_logits: torch.Tensor,
    student_starts: list[int],
    student_lens: list[int],
    teacher_model: ICoTModel,
    t_xs: torch.Tensor,
    teacher_starts: list[int],
    teacher_lens: list[int],
    *,
    teacher_r_burrow: int,
    kl_temp: float,
    use_bf16: bool,
    device_type: str,
) -> torch.Tensor:
    """Compute temperature-scaled KL(teacher_with_cot || student_zero_cot) on exact answer tokens."""
    with torch.no_grad(), torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
        t_logits, _, _ = teacher_model(
            t_xs, targets=None, **_depth_kw(teacher_model, teacher_r_burrow), intra_doc_mask=False, use_flex_mask=False
        )

    s_slices: list[torch.Tensor] = []
    t_slices: list[torch.Tensor] = []
    for i, (ss, sl, ts, tl) in enumerate(zip(student_starts, student_lens, teacher_starts, teacher_lens)):
        n = min(sl, tl)
        if n <= 0:
            continue
        s_slices.append(student_logits[i, ss : ss + n])
        t_slices.append(t_logits[i, ts : ts + n])
    if not s_slices:
        return student_logits.new_zeros(())

    s_cat = torch.cat(s_slices, dim=0).float() / kl_temp
    t_cat = torch.cat(t_slices, dim=0).float() / kl_temp
    log_p_s = F.log_softmax(s_cat, dim=-1)
    p_t = F.softmax(t_cat, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (kl_temp * kl_temp)


def _lf_slices(xs: torch.Tensor, token_limit: int | None):
    """Keep adjacent twins together, even when a long bucket needs several backward passes."""
    if token_limit is None or xs.numel() <= token_limit:
        yield slice(None)
        return
    rows = (token_limit // xs.size(1)) // 2 * 2
    if rows < 2:
        raise ValueError("Loop Fuel token limit must fit at least two padded rows")
    for start in range(0, len(xs), rows):
        yield slice(start, start + rows)


def _compress_dropped_trace_for_ctc(
    tok: Tokenizer,
    trace: list[str],
    drop_steps: int,
    c_len: int,
    pad_id: int,
) -> list[int]:
    """Compress dropped trace steps `trace[:drop_steps]` into a valid CTC target sequence fitting `c_len` cycles."""
    d = max(0, min(int(drop_steps), len(trace)))
    if d <= 0 or c_len <= 0:
        return []
    per_step: list[list[int]] = []
    for st in trace[:d]:
        ids = [tid for tid in tok.encode(st, add_special_tokens=False).ids if tid != pad_id]
        if ids:
            per_step.append(ids)
    if not per_step:
        return []

    def _ctc_min_len(seq: list[int]) -> int:
        if not seq:
            return 0
        return len(seq) + sum(1 for a, b in zip(seq, seq[1:]) if a == b)

    flat = [tid for st in per_step for tid in st]
    if _ctc_min_len(flat) <= c_len:
        return flat

    key_toks = [st[-1] for st in per_step]
    if _ctc_min_len(key_toks) <= c_len:
        return key_toks

    dedup: list[int] = []
    for tid in key_toks:
        if not dedup or dedup[-1] != tid:
            dedup.append(tid)
    if len(dedup) <= c_len:
        return dedup

    idxs = [round(j * (len(dedup) - 1) / max(1, c_len - 1)) for j in range(c_len)]
    out: list[int] = []
    for idx in idxs:
        tid = dedup[idx]
        if not out or out[-1] != tid:
            out.append(tid)
    return out


def _build_ctc_entries(
    tok: Tokenizer,
    items: list[tuple[str, list[str], str, int]],
    valid_mask: torch.Tensor,
    c_len: int,
    pad_id: int,
) -> list[tuple[int, list[int]] | None]:
    """Pair each row with `(trigger_pos, dropped_trace_ctc_ids)` when trace steps were dropped."""
    entries: list[tuple[int, list[int]] | None] = []
    vm_cpu = valid_mask.detach().to("cpu")
    for row_idx, (_prompt, trace, _ans, drop_steps) in enumerate(items):
        if row_idx >= vm_cpu.shape[0]:
            entries.append(None)
            continue
        row_valid = vm_cpu[row_idx].nonzero(as_tuple=False)
        if row_valid.numel() == 0:
            entries.append(None)
            continue
        trig_pos = int(row_valid[0].item())
        target_ids = _compress_dropped_trace_for_ctc(tok, trace, drop_steps, c_len, pad_id)
        entries.append((trig_pos, target_ids) if target_ids else None)
    return entries


def _compute_weaver_ctc_loss(
    raw_model: Any,
    sym_tape: torch.Tensor,
    entries: list[tuple[int, list[int]] | None],
    *,
    pad_id: int,
    mb_ctc_count: int,
) -> torch.Tensor | None:
    """Compute Weaver-29M Stage-2 CTC alignment loss over dropped-trace trigger positions."""
    b, t_len, c_len, _ = sym_tape.shape
    row_idxs: list[int] = []
    pos_idxs: list[int] = []
    flat_targets: list[int] = []
    target_lens: list[int] = []
    for i, entry in enumerate(entries):
        if entry is None or i >= b:
            continue
        trig_pos, target_ids = entry
        if not target_ids or trig_pos < 0 or trig_pos >= t_len:
            continue
        row_idxs.append(i)
        pos_idxs.append(trig_pos)
        flat_targets.extend(target_ids)
        target_lens.append(len(target_ids))
    if not row_idxs:
        return None

    device = sym_tape.device
    row_t = torch.tensor(row_idxs, dtype=torch.long, device=device)
    pos_t = torch.tensor(pos_idxs, dtype=torch.long, device=device)
    sym_trig = sym_tape[row_t, pos_t]  # [N_trig, C, d_model]
    ctc_logits = raw_model.ctc_logits(sym_trig)  # [N_trig, C, V]
    with torch.amp.autocast(device_type=device.type, enabled=False):
        log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # [C, N_trig, V]
        input_lengths = torch.full((len(row_idxs),), c_len, dtype=torch.long, device=device)
        targets_t = torch.tensor(flat_targets, dtype=torch.long, device=device)
        target_lengths = torch.tensor(target_lens, dtype=torch.long, device=device)
        per_item = F.ctc_loss(
            log_probs,
            targets_t,
            input_lengths,
            target_lengths,
            blank=pad_id,
            reduction="none",
            zero_infinity=True,
        )
        per_item = per_item / target_lengths.clamp_min(1).to(torch.float32)
        return per_item.sum() / float(max(1, mb_ctc_count))


def run_icot(cfg: Trapdoor24ICoTConfig) -> Path:
    if cfg.ctc_coeff < 0.0:
        raise ValueError(f"ctc_coeff must be >= 0, got {cfg.ctc_coeff}")
    if cfg.lf_microbatch_tokens is not None:
        if cfg.kl_coeff:
            raise ValueError("Loop Fuel row splitting requires teacher KL to be disabled")
        if cfg.lf_microbatch_tokens < 2 * cfg.lf_max_len:
            raise ValueError("Loop Fuel token limit must fit two rows from the longest bucket")
    console = Console()
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed + 77)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda"
    run_dir = Path(cfg.runs_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(cfg.tokenizer_path)
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    assert eos_id is not None and pad_id is not None, "Tokenizer must define <|eos|> and <|pad|>"

    raw_model, _init_ckpt = load_model_from_ckpt(Path(cfg.init_from), device, kernel_backend=cfg.kernels)
    if not isinstance(raw_model, ICoTModel):
        raise TypeError(f"Unsupported iCoT model: {type(raw_model).__name__}")
    tok_sha = verify_parent_tokenizer(
        _init_ckpt, cfg.tokenizer_path, vocab_size=tok.get_vocab_size()
    )
    arch_name = getattr(raw_model, "ARCH", "trapdoor24")
    icot_manifests: dict[str, Any] = {}
    if cfg.loop_fuel_jsonl:
        lf_path = Path(cfg.loop_fuel_jsonl)
        lf_manifest = lf_path.parent / "manifest.json"
        icot_manifests["loop_fuel"] = {
            "id": lf_path.parent.name,
            **({"manifest_sha256": sha256_file(lf_manifest)} if lf_manifest.is_file() else {}),
        }
    icot_provenance = build_provenance(
        arch=arch_name,
        stage="sft_v1/reasoning",
        recipe="loop_fuel_path_a" if cfg.loop_fuel_jsonl else "icot_stage2",
        run_id=cfg.run_name,
        tokenizer_path=cfg.tokenizer_path,
        tokenizer_sha256=tok_sha,
        data_manifests=icot_manifests,
        parent_path=cfg.init_from,
        parent_state=_init_ckpt,
    )
    del _init_ckpt
    use_weaver_ctc = cfg.ctc_coeff > 0.0
    if use_weaver_ctc:
        if arch_name != "weaver29":
            raise ValueError(f"ctc_coeff={cfg.ctc_coeff} is only supported for weaver29, got {arch_name!r}")
        raw_model.enable_ctc_bridge()
    mask_router = supports_kwarg(raw_model.forward, "active_mask")
    is_mantis = _is_mantis(raw_model)
    use_nine_cycle = is_mantis and int(getattr(raw_model.cfg, "default_eval_cycles", 9)) == 9
    base_grad_ckpt = bool(getattr(raw_model.cfg, "grad_checkpoint_burrow", False))
    if cfg.kernels == "custom":
        raw_model.kernels.overrides.update({
            "trapdoor_sinkhorn": "custom",
            "trapdoor_mhc_scatter_combine": "custom",
            "trapdoor_mhc_mix_writeback": "custom",
            "trapdoor_moe_decode": "custom",
        })
        if is_mantis and arch_name not in ("weaver29", "termite35", "nautilus24"):
            raw_model.kernels.overrides.update({
                "mantis_compare_prep": "custom",
                "mantis_compare_writeback": "custom",
                "mantis_compare_decode": (
                    "torch"
                    if (arch_name in RAPTOR_ARCHES or arch_name == "kestrel50")
                    else "custom"
                ),
            })
            if arch_name == "kestrel50":
                raw_model.kernels.overrides["kestrel_film_swiglu"] = "custom"
    raw_model.train()

    # Load iCoT datasets (either Loop-Fuel multi-family JSONL or legacy PrOntoQA + pointer dir)
    use_loop_fuel = bool(cfg.loop_fuel_jsonl)
    lf_sampler: LoopFuelBatchSampler | None = None
    lf_val_by_fam: dict[str, list[dict[str, Any]]] = {}
    pq_train: list[dict[str, Any]] = []
    pq_dev: list[dict[str, Any]] = []
    ptr_train: list[dict[str, Any]] = []
    ptr_val: list[dict[str, Any]] = []

    if cfg.icot_data_dir and Path(cfg.icot_data_dir).exists():
        icot_dir = Path(cfg.icot_data_dir)
        if (icot_dir / "prontoqa_dev_pairs.jsonl").exists():
            pq_dev = [json.loads(l) for l in (icot_dir / "prontoqa_dev_pairs.jsonl").open("r", encoding="utf-8") if l.strip()]
        if (icot_dir / "pointer_val.jsonl").exists():
            ptr_val = [json.loads(l) for l in (icot_dir / "pointer_val.jsonl").open("r", encoding="utf-8") if l.strip()]
        if not use_loop_fuel:
            pq_train = [json.loads(l) for l in (icot_dir / "prontoqa_train_pairs.jsonl").open("r", encoding="utf-8") if l.strip()]
            ptr_train = [json.loads(l) for l in (icot_dir / "pointer_train.jsonl").open("r", encoding="utf-8") if l.strip()]
            rng.shuffle(pq_train)
            rng.shuffle(ptr_train)

    if use_loop_fuel:
        assert cfg.loop_fuel_jsonl is not None
        with Path(cfg.loop_fuel_jsonl).open("r", encoding="utf-8") as fh:
            lf_all = [json.loads(line) for line in fh if line.strip()]
        if cfg.loop_fuel_val_jsonl:
            lf_train_recs = lf_all
            lf_val_by_fam = load_loop_fuel_val(Path(cfg.loop_fuel_val_jsonl), lf_all)
        else:
            lf_train_recs, lf_val_by_fam = split_loop_fuel_train_val(
                lf_all, val_per_family=cfg.loop_fuel_val_per_family, seed=cfg.seed + 99
            )
        lf_sampler = LoopFuelBatchSampler(
            lf_train_recs,
            tok,
            max_len=cfg.lf_max_len,
            buckets=LOOP_FUEL_BUCKETS,
            seed=cfg.seed + 101,
            balance_mode=cfg.balance_mode,
        )
        if lf_sampler.rejected_count > 0:
            console.print(f"[yellow]LoopFuelBatchSampler rejected {lf_sampler.rejected_count} oversized/invalid groups[/yellow]")
    elif not pq_train:
        raise ValueError("Provide either --loop-fuel-jsonl or --icot-data-dir with prontoqa_train_pairs.jsonl")

    replay = (
        ReplayMixer(Path(cfg.replay_shards_dir), cfg.replay_seq_len, cfg.replay_batch_size, cfg.seed + 13)
        if cfg.replay_shards_dir and Path(cfg.replay_shards_dir).exists()
        else None
    )
    if replay is not None and not replay.available():
        replay = None

    if cfg.optimizer == "muon":
        optimizer: Any = MuonAdamW(
            raw_model.param_groups(
                cfg.weight_decay,
                use_muon=True,
                muon_weight_decay=cfg.muon_weight_decay,
                core_lr_mult=cfg.core_lr_mult,
            ),
            muon_lr=cfg.muon_lr,
            adam_lr=cfg.adam_lr,
            muon_weight_decay=cfg.muon_weight_decay,
            adam_weight_decay=cfg.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            raw_model.param_groups(cfg.weight_decay, use_muon=False),
            lr=cfg.adam_lr,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )

    if cfg.compile_model and device.type == "cuda":
        # Alternating short Loop Fuel buckets and 2048-token replay makes Inductor
        # generalize the FlexAttention block grid. Kestrel needs a static grid per
        # shape to avoid CantSplit during code generation on the replay batches.
        static_buckets = arch_name == "kestrel25" and use_loop_fuel
        torch._dynamo.config.cache_size_limit = 64 if static_buckets else 32
        compiled_model: Any = torch.compile(raw_model, dynamic=False if static_buckets else None)
    else:
        if (
            cfg.compile_cycle_body
            and device.type == "cuda"
            and hasattr(raw_model, "compile_cycle_body")
        ):
            raw_model.compile_cycle_body(dynamic=True)
        compiled_model = raw_model

    p2a_end = max(1, round(cfg.total_steps * cfg.phase2a_frac))
    p2b_end = max(p2a_end + 1, round(cfg.total_steps * cfg.phase2b_frac))
    run_steps = p2a_end if cfg.phase2a_only else cfg.total_steps
    ckpt_cfg = {"model": raw_model.cfg.to_dict(), "train": cfg.to_dict()}

    gpu_mon = GpuMonitor()
    logger = TelemetryLogger(
        run_dir,
        config_dict={
            **cfg.to_dict(),
            "arch": arch_name,
            "stage": "stage2_icot",
            "param_count": raw_model.count_parameters(),
            "p2a_end": p2a_end,
            "p2b_end": p2b_end,
            "run_steps": run_steps,
            "n_pq_train_pairs": len(pq_train),
            "n_ptr_train": len(ptr_train),
            "loop_fuel_mode": use_loop_fuel,
            "loop_fuel_families": lf_sampler.families if lf_sampler is not None else [],
            "lf_train_rows": sum(lf_sampler.bucket_rows.values()) if lf_sampler else 0,
            "lf_val_groups": {f: len(groups) for f, groups in lf_val_by_fam.items()},
            "replay_active": replay is not None,
            "replay_domains": [s[0] for s in replay.streams] if replay else [],
        },
    )

    console.print(
        f"[cyan]{arch_name} Stage 2 iCoT `{cfg.run_name}` | init={cfg.init_from} | "
        f"steps={run_steps} (2A:{p2a_end}, 2B:{p2b_end}, 2C:{cfg.total_steps}) | "
        f"kl={cfg.kl_coeff} | replay={replay is not None}[/cyan]"
    )

    teacher_model: ICoTModel | None = None
    ema: ModelEMA | None = None
    pq_cursor = 0
    ptr_cursor = 0
    tokens_seen = 0
    cumulative_flops = 0.0
    train_loss_ema: float | None = None
    lf_family_losses: dict[str, list[float]] = {}
    t_start = time.perf_counter()

    def _next_pq_pairs(n: int) -> list[dict[str, Any]]:
        nonlocal pq_cursor
        out: list[dict[str, Any]] = []
        for _ in range(n):
            if pq_cursor >= len(pq_train):
                rng.shuffle(pq_train)
                pq_cursor = 0
            out.append(pq_train[pq_cursor])
            pq_cursor += 1
        return out

    def _next_ptr_rows(n: int) -> list[dict[str, Any]]:
        nonlocal ptr_cursor
        out: list[dict[str, Any]] = []
        for _ in range(n):
            if ptr_cursor >= len(ptr_train):
                rng.shuffle(ptr_train)
                ptr_cursor = 0
            out.append(ptr_train[ptr_cursor])
            ptr_cursor += 1
        return out

    eval_depth = 9 if use_nine_cycle else 12
    eval_pq_depths = (0, 3, 9, 12) if use_nine_cycle else (0, 4, 12, 16)

    def _run_eval(cur_step: int, tag: str = "") -> dict[str, Any]:
        raw_model.eval()
        ev: dict[str, Any] = {"step": cur_step, "tokens_seen": tokens_seen, "tag": tag}
        if pq_dev:
            if cur_step <= p2b_end:
                tr_res = eval_prontoqa_icot(
                    raw_model, tok, pq_dev, r_burrow=eval_depth, max_pairs=cfg.eval_pq_pairs, device=device, allow_trace=True
                )
                ev["pq_dev_trace_paired_rb12"] = tr_res["paired_acc"]
                ev["pq_dev_trace_by_hop"] = tr_res["paired_by_hop"]
            for rb, key_rb in zip(eval_pq_depths, (0, 4, 12, 16)):
                zc_res = eval_prontoqa_icot(
                    raw_model, tok, pq_dev, r_burrow=rb, max_pairs=cfg.eval_pq_pairs, device=device, allow_trace=False
                )
                ev[f"pq_dev_zerocot_paired_rb{key_rb}"] = zc_res["paired_acc"]
                if key_rb == 12:
                    ev["pq_dev_zerocot_single_rb12"] = zc_res["single_acc"]
                    ev["pq_dev_zerocot_by_hop_rb12"] = zc_res["paired_by_hop"]
        if ptr_val:
            ev["ptr_val_trace_em_rb12"] = eval_pointer_icot(
                raw_model, tok, ptr_val, r_burrow=eval_depth, max_items=cfg.eval_ptr_items, device=device, allow_trace=True
            )
            ev["ptr_val_zerocot_em_rb12"] = eval_pointer_icot(
                raw_model, tok, ptr_val, r_burrow=eval_depth, max_items=cfg.eval_ptr_items, device=device, allow_trace=False
            )
        if lf_val_by_fam:
            trace_kept_fams = {
                f
                for f, ov in (cfg.family_drop_overrides or {}).items()
                if float(ov.get("phase2a_frac", 0.0)) >= 1.0 and f in lf_val_by_fam
            }
            if cur_step <= p2b_end:
                ev["lf_val_trace_rb12"] = eval_loop_fuel_families(
                    raw_model, tok, lf_val_by_fam, r_burrow=eval_depth, max_per_family=cfg.lf_eval_per_family, device=device, allow_trace=True
                )
            elif trace_kept_fams:
                # Path A: evaluate trace-kept families (e.g. word_math_steps) in compact-trace mode even in Phase 2C/final!
                ev["lf_val_trace_rb12"] = eval_loop_fuel_families(
                    raw_model,
                    tok,
                    {f: lf_val_by_fam[f] for f in sorted(trace_kept_fams)},
                    r_burrow=eval_depth,
                    max_per_family=cfg.lf_eval_per_family,
                    device=device,
                    allow_trace=True,
                )
            ev["lf_val_zerocot_rb12"] = eval_loop_fuel_families(
                raw_model, tok, lf_val_by_fam, r_burrow=eval_depth, max_per_family=cfg.lf_eval_per_family, device=device, allow_trace=False
            )
        if cfg.lua_exec_val_jsonl and Path(cfg.lua_exec_val_jsonl).exists():
            if is_mantis:
                lua_res = eval_lua_exec_mantis(
                    raw_model, tok, Path(cfg.lua_exec_val_jsonl), cycles=eval_depth, max_items=cfg.eval_lua_items, device=device
                )
            else:
                lua_res = eval_lua_exec(
                    raw_model, tok, Path(cfg.lua_exec_val_jsonl), r_burrow=eval_depth, max_items=cfg.eval_lua_items, device=device
                )
            ev["lua_exec_id_em_rb12"] = lua_res["exact_match"]
        raw_model.train()
        logger.log_eval(ev)
        pq_str = ""
        if pq_dev:
            pq_str = (
                f"pq_trace={ev.get('pq_dev_trace_paired_rb12', -1)*100:.1f}% | "
                f"pq_0cot(rb0/4/12/16)={ev['pq_dev_zerocot_paired_rb0']*100:.1f}/"
                f"{ev['pq_dev_zerocot_paired_rb4']*100:.1f}/"
                f"{ev['pq_dev_zerocot_paired_rb12']*100:.1f}/"
                f"{ev['pq_dev_zerocot_paired_rb16']*100:.1f}% | "
            )
        lf_str = ""
        if "lf_val_zerocot_rb12" in ev:
            mode_k = "lf_val_trace_rb12" if (cur_step <= p2a_end and "lf_val_trace_rb12" in ev) else "lf_val_zerocot_rb12"
            lbl = "lf_tr" if mode_k == "lf_val_trace_rb12" else "lf_0c"
            lf_parts = [f"{k[:4]}={v['row_acc']*100:.0f}%" for k, v in ev[mode_k].items()]
            lf_str = f"{lbl}({','.join(lf_parts)}) | "
        console.print(
            f"[green]EVAL step={cur_step} {tag} | {pq_str}{lf_str}"
            f"ptr_0cot={ev.get('ptr_val_zerocot_em_rb12', -1)*100:.1f}% | "
            f"lua={ev.get('lua_exec_id_em_rb12', -1)*100:.1f}%[/green]"
        )
        return ev

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>5.1f}%"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        ptask = progress.add_task(cfg.run_name, total=run_steps)

        for step in range(run_steps):
            # Phase transition: save frozen Phase-2A teacher before hop dropping begins
            if step == p2a_end and teacher_model is None:
                save_checkpoint(
                    run_dir / "ckpt_teacher_cot.pt",
                    raw_model,
                    optimizer,
                    ckpt_cfg,
                    step,
                    tokens_seen,
                    cumulative_flops,
                    arch=arch_name,
                    provenance=icot_provenance,
                )
                _run_eval(step, tag="phase2a_end")
                if cfg.kl_coeff > 0.0:
                    teacher_model = copy.deepcopy(raw_model).to(device).eval()
                    for p in teacher_model.parameters():
                        p.requires_grad_(False)
                    console.print(f"[magenta][step={step}] Froze Phase-2A CoT teacher for Phase 2C KL distillation[/magenta]")

            mid_p2b = (p2a_end + p2b_end) // 2
            if cfg.save_mid_phase2b_ckpt and step == mid_p2b:
                save_checkpoint(
                    run_dir / f"ckpt_step{step}.pt",
                    raw_model,
                    optimizer,
                    ckpt_cfg,
                    step,
                    tokens_seen,
                    cumulative_flops,
                    arch=arch_name,
                    provenance=icot_provenance,
                )

            if step == p2b_end:
                save_checkpoint(
                    run_dir / "ckpt_phase2b_end.pt",
                    raw_model,
                    optimizer,
                    ckpt_cfg,
                    step,
                    tokens_seen,
                    cumulative_flops,
                    arch=arch_name,
                    provenance=icot_provenance,
                )
                if cfg.use_ema and ema is None:
                    ema = ModelEMA(raw_model, decay=cfg.ema_decay)
                _run_eval(step, tag="phase2b_end")
                console.print(f"[magenta][step={step}] Entered Phase 2C: 100% zero-CoT Burrow strike + EMA[/magenta]")

            # LR schedule (cosine over run_steps)
            adam_lr = cosine_lr_at_step(step, cfg.warmup_steps, run_steps, cfg.adam_lr, cfg.min_lr_ratio)
            muon_lr = cosine_lr_at_step(step, cfg.warmup_steps, run_steps, cfg.muon_lr, cfg.min_lr_ratio)
            if isinstance(optimizer, MuonAdamW):
                optimizer.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
            else:
                for pg in optimizer.param_groups:
                    pg["lr"] = adam_lr

            r_burrow = _sample_r_burrow(
                step, p2a_end, p2b_end, rng, allow_r20=cfg.r_burrow_max_20, is_mantis=use_nine_cycle
            )
            use_kl_now = (step >= p2b_end) and (cfg.kl_coeff > 0.0) and (teacher_model is not None)

            # Build all microbatches for this step so global-step weight denominator is exact!
            # Structure: (xs, ys, ws, vm, use_intra, s_starts, s_lens, teacher_pack_or_None, ctc_entries_or_None)
            mbs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, list[int], list[int], Any, Any]] = []
            drop_fracs: list[float] = []
            lf_nonpad_toks = 0
            lf_total_toks = 0
            lf_mb_families: list[str] = []

            if lf_sampler is not None:
                for _ in range(cfg.lf_mbs_per_step):
                    encoded_items, lf_items, pad_len, family, df_list = (
                        lf_sampler.sample_encoded_microbatch(
                            cfg.lf_batch_size,
                            step,
                            p2a_end,
                            p2b_end,
                            eos_id=eos_id,
                            w_trace=cfg.w_trace,
                            w_answer=cfg.w_answer,
                            w_eos=cfg.w_eos,
                            phase2c_anchor_prob=cfg.phase2c_anchor_prob,
                            total_steps=cfg.total_steps,
                            family_drop_overrides=cfg.family_drop_overrides,
                        )
                    )
                    lf_mb_families.append(family)
                    drop_fracs.extend(df_list)
                    xs, ys, ws, vm, ss, sl, mb_nonpad, mb_intra = collate_preencoded_icot_batch(
                        encoded_items,
                        max_len=pad_len,
                        eos_id=eos_id,
                        pad_id=pad_id,
                        device=device,
                        pack=bool(cfg.pack_lf_batches and not use_kl_now and not use_weaver_ctc),
                    )
                    lf_nonpad_toks += mb_nonpad
                    lf_total_toks += int(xs.numel())
                    t_pack = None
                    if use_kl_now:
                        tch_items = [(p, tr, ans, 0) for (p, tr, ans, _d) in lf_items]
                        t_pad = _bucket_for_len(
                            max(
                                len(tok.encode(p, add_special_tokens=False).ids)
                                + len(tok.encode(" ".join(tr) + " |", add_special_tokens=False).ids)
                                + len(tok.encode(ans, add_special_tokens=False).ids)
                                + 8
                                for (p, tr, ans, _) in tch_items
                            ),
                            lf_sampler.buckets,
                        )
                        txs, _, _, _, ts, tl = collate_icot_batch(
                            tok, tch_items, max_len=t_pad, eos_id=eos_id, pad_id=pad_id,
                            w_trace=cfg.w_trace, w_answer=cfg.w_answer, w_eos=cfg.w_eos, device=device,
                        )
                        t_pack = (txs, ts, tl)
                    ctc_entries = (
                        _build_ctc_entries(tok, lf_items, vm, r_burrow, pad_id)
                        if (use_weaver_ctc and not mb_intra)
                        else None
                    )
                    mbs.append((xs, ys, ws, vm, mb_intra, ss, sl, t_pack, ctc_entries))
            else:
                for _ in range(cfg.pq_mbs_per_step):
                    pairs = _next_pq_pairs(cfg.pq_pairs_per_mb)
                    stu_items: list[tuple[str, list[str], str, int]] = []
                    tch_items = []
                    for pr in pairs:
                        d = sample_drop_steps(
                            len(pr["a"]["trace"]), step, p2a_end, p2b_end, rng,
                            phase2c_anchor_prob=cfg.phase2c_anchor_prob,
                        )
                        drop_fracs.append(d / max(1, len(pr["a"]["trace"])))
                        t_idx = rng.randrange(5) if cfg.paraphrase_train else 0
                        for side in ("a", "b"):
                            p_txt = paraphrase_prontoqa_prompt(pr[side]["prompt"], t_idx) if cfg.paraphrase_train else pr[side]["prompt"]
                            stu_items.append((p_txt, pr[side]["trace"], pr[side]["answer"], d))
                            if use_kl_now:
                                tch_items.append((p_txt, pr[side]["trace"], pr[side]["answer"], 0))
                    xs, ys, ws, vm, ss, sl = collate_icot_batch(
                        tok, stu_items, max_len=cfg.pq_max_len, eos_id=eos_id, pad_id=pad_id,
                        w_trace=cfg.w_trace, w_answer=cfg.w_answer, w_eos=cfg.w_eos, device=device,
                    )
                    t_pack = None
                    if use_kl_now:
                        txs, _, _, _, ts, tl = collate_icot_batch(
                            tok, tch_items, max_len=cfg.pq_max_len, eos_id=eos_id, pad_id=pad_id,
                            w_trace=cfg.w_trace, w_answer=cfg.w_answer, w_eos=cfg.w_eos, device=device,
                        )
                        t_pack = (txs, ts, tl)
                    ctc_entries = (
                        _build_ctc_entries(tok, stu_items, vm, r_burrow, pad_id) if use_weaver_ctc else None
                    )
                    mbs.append((xs, ys, ws, vm, False, ss, sl, t_pack, ctc_entries))

                ptr_rows = _next_ptr_rows(cfg.ptr_batch_size)
                ptr_items: list[tuple[str, list[str], str, int]] = []
                for row in ptr_rows:
                    d = sample_drop_steps(
                        len(row["trace"]), step, p2a_end, p2b_end, rng,
                        phase2c_anchor_prob=cfg.phase2c_anchor_prob,
                    )
                    ptr_items.append((row["prompt"], row["trace"], row["answer"], d))
                pxs, pys, pws, pvm, pss, psl = collate_icot_batch(
                    tok, ptr_items, max_len=cfg.ptr_max_len, eos_id=eos_id, pad_id=pad_id,
                    w_trace=cfg.w_trace, w_answer=cfg.w_answer, w_eos=cfg.w_eos, device=device,
                )
                ptr_ctc = _build_ctc_entries(tok, ptr_items, pvm, r_burrow, pad_id) if use_weaver_ctc else None
                mbs.append((pxs, pys, pws, pvm, False, pss, psl, None, ptr_ctc))

            replay_mb_index = -1
            if replay is not None:
                rxs, rys, rws, rvm, r_intra, _ = replay.next_microbatch(device)
                replay_mb_index = len(mbs)
                mbs.append((rxs, rys, rws, rvm, r_intra, [], [], None, None))

            # Equalize step contribution across microbatches cleanly:
            # Each microbatch normalizes its own weighted CE by its own active weight sum,
            # averaged across the `len(mbs)` microbatches (so 2048-tok replay doesn't drown short 10-tok answers!).
            n_mbs = len(mbs)
            n_kl_mbs = max(1, sum(1 for item in mbs if item[7] is not None))
            n_ctc_mbs = max(
                1,
                sum(1 for item in mbs if item[8] is not None and any(e is not None for e in item[8])),
            )
            supports_aux_roles = supports_kwarg(raw_model.forward_hidden, "aux_roles")
            uses_tok_mult = bool(getattr(raw_model, "uses_token_weight_multipliers", False))
            uses_portia_aux = (
                getattr(raw_model, "ARCH", "") == "portia28"
                and bool(getattr(raw_model, "uses_microbatch_aux", False))
            )
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            raw_model.reset_load_stats()

            step_ce_t = torch.zeros((), dtype=torch.float32, device=device)
            step_kl_t = torch.zeros((), dtype=torch.float32, device=device)
            step_ctc_t = torch.zeros((), dtype=torch.float32, device=device)
            lf_mb_ce_tensors: list[tuple[str, torch.Tensor]] = []
            step_toks = 0
            step_flops = 0.0
            if arch_name == "nautilus24" and not base_grad_ckpt:
                raw_model.cfg.grad_checkpoint_burrow = r_burrow >= 16
            try:
                for mb_index, (inputs, targets, weights, valid, use_intra, ss, sl, t_pack, ctc_entries) in enumerate(mbs):
                    w_sum = weights.sum().clamp_min(1e-6)
                    v_cnt = valid.sum().to(torch.float32).clamp_min(1.0)
                    mb_ctc_count = (
                        sum(1 for e in ctc_entries if e is not None) if ctc_entries is not None else 0
                    )
                    # Normalize each chunk by the full logical batch, including the z-loss.
                    limit = cfg.lf_microbatch_tokens if mb_index < len(lf_mb_families) else None
                    mb_ce_t = torch.zeros((), dtype=torch.float32, device=device)
                    is_replay_mb = mb_index == replay_mb_index
                    replay_roles = replay.last_roles if (is_replay_mb and replay is not None) else None
                    row_slices = list(_lf_slices(inputs, limit))
                    n_row_chunks = max(1, len(row_slices))
                    for rows in row_slices:
                        xs, ys, ws, vm = inputs[rows], targets[rows], weights[rows], valid[rows]
                        slice_ctc = ctc_entries[rows] if ctc_entries is not None else None
                        need_tape = (
                            use_weaver_ctc
                            and slice_ctc is not None
                            and any(e is not None for e in slice_ctc)
                            and r_burrow > 0
                        )
                        # Count real prompt and target inputs, excluding right padding from router stats.
                        load_kw = {"active_mask": xs.ne(pad_id)} if mask_router else {}
                        tape_kw = {"return_tape": True} if need_tape else {}
                        extra_kw: dict[str, Any] = {}
                        if supports_aux_roles:
                            if is_replay_mb:
                                if replay_roles is not None:
                                    extra_kw["aux_roles"] = replay_roles[rows]
                            else:
                                extra_kw["aux_roles"] = _icot_aux_roles(xs, vm, pad_id=pad_id)
                        if uses_portia_aux:
                            extra_kw["aux_targets"] = ys
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            logits, _, diag = compiled_model(
                                xs,
                                targets=None,
                                **_depth_kw(raw_model, r_burrow),
                                intra_doc_mask=use_intra,
                                use_flex_mask=use_intra,
                                track_load=True,
                                **load_kw,
                                **tape_kw,
                                **extra_kw,
                            )
                        eff_ws = ws
                        if uses_tok_mult:
                            tok_mult = raw_model.consume_token_weight_multipliers()
                            if tok_mult is not None:
                                ws_f = ws.float()
                                vm_f = vm.float()
                                base_s = (ws_f * vm_f).sum()
                                scaled_ws = ws_f * tok_mult.to(device=ws.device, dtype=torch.float32)
                                scaled_s = (scaled_ws * vm_f).sum()
                                if float(scaled_s.item()) > 0.0 and float(base_s.item()) > 0.0:
                                    eff_ws = scaled_ws * (base_s / scaled_s)
                                else:
                                    eff_ws = scaled_ws
                        ce_sum, unwt_sum, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                            logits, ys, eff_ws, valid_mask=vm, z_loss_coeff=cfg.z_loss_coeff
                        )
                        mb_loss = (ce_sum / w_sum + z_sum / v_cnt) / float(n_mbs)
                        if uses_portia_aux:
                            mb_aux = raw_model.consume_microbatch_aux_loss()
                            if mb_aux is not None:
                                mb_loss = mb_loss + mb_aux / float(n_mbs * n_row_chunks)
                        if need_tape and diag is not None and "sym_tape" in diag:
                            assert slice_ctc is not None
                            ctc_chunk = _compute_weaver_ctc_loss(
                                raw_model,
                                diag["sym_tape"],
                                slice_ctc,
                                pad_id=pad_id,
                                mb_ctc_count=mb_ctc_count,
                            )
                            if ctc_chunk is not None:
                                mb_loss = mb_loss + (cfg.ctc_coeff / float(n_ctc_mbs)) * ctc_chunk
                                step_ctc_t = step_ctc_t + ctc_chunk.detach() / float(n_ctc_mbs)
                        if t_pack is not None and teacher_model is not None:
                            txs, ts, tl = t_pack
                            kl_val = _compute_teacher_kl(
                                logits, ss, sl, teacher_model, txs, ts, tl,
                                teacher_r_burrow=cfg.teacher_r_burrow,
                                kl_temp=cfg.kl_temp,
                                use_bf16=use_bf16,
                                device_type=device.type,
                            )
                            mb_loss = mb_loss + (cfg.kl_coeff / float(n_kl_mbs)) * kl_val
                            step_kl_t = step_kl_t + kl_val.detach() / float(n_kl_mbs)
                        mb_loss.backward()
                        mb_ce_t = mb_ce_t + unwt_sum.detach() / v_cnt
                    step_ce_t = step_ce_t + mb_ce_t / float(n_mbs)
                    if mb_index < len(lf_mb_families):
                        lf_mb_ce_tensors.append((lf_mb_families[mb_index], mb_ce_t))
                    btoks = int(inputs.numel())
                    step_toks += btoks
                    step_flops += raw_model.cfg.training_flops_per_token(inputs.shape[1], **_depth_kw(raw_model, r_burrow)) * btoks
            finally:
                if arch_name == "nautilus24" and not base_grad_ckpt:
                    raw_model.cfg.grad_checkpoint_burrow = base_grad_ckpt

            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Nonfinite grad_norm={grad_norm} at step {step}")
            optimizer.step()
            if arch_name == "nautilus24":
                lb_stats = raw_model.update_load_balance_biases(cfg.load_balance_eta, zero_center=True)
            else:
                lb_stats = raw_model.update_load_balance_biases(cfg.load_balance_eta)
            if ema is not None:
                ema.update(raw_model)

            step_ce = float(step_ce_t.item())
            step_kl = float(step_kl_t.item())
            step_ctc = float(step_ctc_t.item())
            for fam_name, ce_t in lf_mb_ce_tensors:
                lf_family_losses.setdefault(fam_name, []).append(float(ce_t.item()))

            tokens_seen += step_toks
            cumulative_flops += step_flops
            dt = time.perf_counter() - t0
            train_loss_ema = step_ce if train_loss_ema is None else (0.95 * train_loss_ema + 0.05 * step_ce)
            progress.update(ptask, advance=1)

            log_shares = lf_sampler is not None and ((step + 1) % 200 == 0 or step + 1 == run_steps)
            if step == 0 or (step + 1) % cfg.log_every == 0 or (step + 1) == run_steps or log_shares:
                lf_metrics = {}
                if log_shares and lf_sampler is not None:
                    lf_metrics = lf_sampler.window_metrics()
                    lf_metrics["lf_mean_mb_ce"] = {f: sum(v) / len(v) for f, v in lf_family_losses.items()}
                    lf_family_losses.clear()
                wall_sec = time.perf_counter() - t_start
                eta_sec = max(0.0, wall_sec / max(1, step + 1) * (run_steps - step - 1))
                phase = "2A" if step < p2a_end else ("2B" if step < p2b_end else "2C")
                logger.log_step({
                    "step": step + 1,
                    "tokens_seen": tokens_seen,
                    "cumulative_flops": cumulative_flops,
                    "wall_sec": wall_sec,
                    "eta_sec": eta_sec,
                    "phase": phase,
                    "drop_frac_mean": sum(drop_fracs) / max(1, len(drop_fracs)),
                    "train_loss": step_ce,
                    "train_loss_ema": train_loss_ema,
                    "kl_loss": step_kl,
                    "ctc_loss": step_ctc,
                    "lr": adam_lr,
                    "muon_lr": muon_lr if cfg.optimizer == "muon" else 0.0,
                    "r_burrow": r_burrow,
                    "grad_norm": grad_norm,
                    "tok_per_sec": step_toks / max(dt, 1e-6),
                    "tflops": step_flops / max(dt, 1e-6) / 1e12,
                    "lf_pad_density": lf_nonpad_toks / max(1, lf_total_toks) if lf_total_toks > 0 else 1.0,
                    **lf_metrics,
                    **lb_stats,
                    **gpu_mon.sample(),
                })

            if (step + 1) % cfg.eval_every == 0 and (step + 1) < run_steps and (step + 1) not in (p2a_end, p2b_end):
                _run_eval(step + 1)

    # Final checkpoint & eval
    final_path = run_dir / ("ckpt_teacher_cot.pt" if cfg.phase2a_only else "ckpt_final.pt")
    save_checkpoint(
        final_path,
        raw_model,
        optimizer,
        ckpt_cfg,
        run_steps,
        tokens_seen,
        cumulative_flops,
        arch=arch_name,
        provenance=icot_provenance,
    )
    _run_eval(run_steps, tag="final")
    if ema is not None:
        with ema.apply_to(raw_model):
            _run_eval(run_steps, tag="final_ema")
            save_checkpoint(
                run_dir / "ckpt_final_ema.pt",
                raw_model,
                optimizer,
                ckpt_cfg,
                run_steps,
                tokens_seen,
                cumulative_flops,
                arch=arch_name,
                extra_payload={"is_ema": True},
                provenance=icot_provenance,
            )

    logger.close()
    wall_min = (time.perf_counter() - t_start) / 60.0
    console.print(f"[bold cyan]Done Stage 2 iCoT `{cfg.run_name}` in {wall_min:.1f} min -> {final_path}[/bold cyan]")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--icot-data-dir", type=str, default=None)
    parser.add_argument("--loop-fuel-jsonl", type=str, default=None, help="Multi-family Loop-Fuel JSONL (single + paired)")
    parser.add_argument("--loop-fuel-val-jsonl", type=str, default=None, help="Optional explicit Loop-Fuel dev JSONL")
    parser.add_argument("--loop-fuel-val-per-family", type=int, default=40)
    parser.add_argument("--lf-batch-size", type=int, default=16)
    parser.add_argument("--lf-mbs-per-step", type=int, default=3)
    parser.add_argument("--lf-max-len", type=int, default=512)
    parser.add_argument("--balance-mode", choices=["uniform", "row"], default="uniform")
    parser.add_argument("--lf-eval-per-family", type=int, default=40)
    parser.add_argument("--replay-shards-dir", type=str, default=None)
    parser.add_argument("--lua-exec-val-jsonl", type=str, default=None)
    parser.add_argument("--run-name", type=str, default="trapdoor24_1B_stage2_icot")
    parser.add_argument("--runs-dir", type=str, default="runs/trapdoor24")
    parser.add_argument("--total-steps", type=int, default=3_200)
    parser.add_argument("--warmup-steps", type=int, default=120)
    parser.add_argument("--phase2a-frac", type=float, default=0.25)
    parser.add_argument("--phase2b-frac", type=float, default=0.75)
    parser.add_argument("--phase2a-only", action="store_true")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--muon-lr", type=float, default=6e-4)
    parser.add_argument("--adam-lr", type=float, default=1e-4)
    parser.add_argument("--core-lr-mult", type=float, default=0.7)
    parser.add_argument("--kl-coeff", type=float, default=0.5)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--ctc-coeff", type=float, default=0.0, help="Weaver-29M Stage-2 CTC opcode alignment weight")
    parser.add_argument("--paraphrase-train", action="store_true")
    parser.add_argument("--pq-max-len", type=int, default=288)
    parser.add_argument("--phase2c-anchor-prob", type=float, default=0.0)
    parser.add_argument("--r-burrow-max-20", action="store_true")
    parser.add_argument("--family-drop-overrides-json", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--kernels", choices=["torch", "custom"], default="torch")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    cfg = Trapdoor24ICoTConfig(
        init_from=args.init_from,
        tokenizer_path=args.tokenizer,
        icot_data_dir=args.icot_data_dir,
        loop_fuel_jsonl=args.loop_fuel_jsonl,
        loop_fuel_val_jsonl=args.loop_fuel_val_jsonl,
        loop_fuel_val_per_family=args.loop_fuel_val_per_family,
        lf_batch_size=args.lf_batch_size,
        lf_mbs_per_step=args.lf_mbs_per_step,
        lf_max_len=args.lf_max_len,
        balance_mode=args.balance_mode,
        lf_eval_per_family=args.lf_eval_per_family,
        replay_shards_dir=args.replay_shards_dir,
        lua_exec_val_jsonl=args.lua_exec_val_jsonl,
        run_name=args.run_name,
        runs_dir=args.runs_dir,
        total_steps=args.total_steps,
        warmup_steps=args.warmup_steps,
        phase2a_frac=args.phase2a_frac,
        phase2b_frac=args.phase2b_frac,
        phase2a_only=args.phase2a_only,
        optimizer=args.optimizer,
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
        core_lr_mult=args.core_lr_mult,
        kl_coeff=args.kl_coeff,
        kl_temp=args.kl_temp,
        ctc_coeff=args.ctc_coeff,
        paraphrase_train=args.paraphrase_train,
        pq_max_len=args.pq_max_len,
        phase2c_anchor_prob=args.phase2c_anchor_prob,
        family_drop_overrides=(
            json.loads(args.family_drop_overrides_json)
            if args.family_drop_overrides_json
            else {}
        ),
        r_burrow_max_20=args.r_burrow_max_20,
        eval_every=args.eval_every,
        kernels=args.kernels,
        compile_model=not args.no_compile,
        seed=args.seed,
    )
    run_icot(cfg)


if __name__ == "__main__":
    main()
