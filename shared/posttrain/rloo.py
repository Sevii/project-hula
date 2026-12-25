"""Verifiable RLOO (REINFORCE Leave-One-Out) post-training for Project Hula checkpoints.

Supports:
  - `lua_exec`: exact binary {0, 1} reward on fresh train-only Lua 5.4 execution prompts.
  - `lua_sft`: strict format + isolated Lua 5.4 WASM unit-test / mutant-kill verification on
    train-only reviewed `v9` Lua tasks (`implement`, `fix`, `edit`, `predict`, `test`).
  - `--probe-only`: measures greedy pass rate, sampled pass@G, mixed-group fraction, failure
    reasons, and cached-vs-uncached log-prob parity before any weight updates.
"""

from __future__ import annotations

import copy
import io
import json
import math
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models import detect_arch, load_model_from_ckpt
from shared.evaluation.instructions import (
    CONTROL_RE,
    DEFAULT_LUA_WASM,
    DEFAULT_LUA_WORKER,
    _check_lua_syntax,
    _extract_lua_code,
    _run_lua_tests_against_impl,
    run_lua_wasm,
)
from shared.model_api import evaluation_kwargs, final_hidden
from shared.optim import cosine_lr_at_step, save_checkpoint
from shared.posttrain.contracts import sha256_file
from shared.posttrain.format import encode_prompt_prefix, special_token_ids
from shared.posttrain.sft import (
    _assert_load_balance_unchanged,
    _git_revision,
    _snapshot_load_balance_buffers,
    _train_forward_kwargs,
    measure_expert_usage_unpadded,
)
from shared.telemetry import GpuMonitor, TelemetryLogger, compute_group_grad_norms

RLOO_FORMAT_VERSION = "hula-rloo-v1"
RLOOTask = Literal["lua_exec", "lua_sft"]

_FORBIDDEN_LUA_REBIND_RE = re.compile(
    r"(?:\blocal\s+(?:function\s+)?(?:assert|pcall|xpcall|error)\b"
    r"|\b(?:assert|pcall|xpcall|error)\s*=(?!=)"
    r"|\bfunction\s+(?:assert|pcall|xpcall|error)\s*\()"
)

_LUA_SAFE_RESTORE_PREAMBLE = (
    "local __H_assert = assert\n"
    "local __H_pcall = pcall\n"
    "local __H_xpcall = xpcall\n"
    "local __H_error = error\n"
)

_LUA_SAFE_RESTORE_POST = (
    "\nassert = __H_assert\n"
    "pcall = __H_pcall\n"
    "xpcall = __H_xpcall\n"
    "error = __H_error\n"
)


@dataclass(frozen=True)
class RLOOPrompt:
    """One verifiable RL prompt with its private grading metadata."""

    id: str
    task: RLOOTask
    category: str
    prompt_ids: list[int]
    max_new_tokens: int
    meta: dict[str, Any]


@dataclass(frozen=True)
class GradedRollout:
    """One sampled completion with its exact token IDs, logp, and verifiable reward."""

    prompt_id: str
    category: str
    prompt_ids: list[int]
    gen_ids: list[int]
    eos_hit: bool
    raw_text: str
    rollout_logp_sum: float
    reward: float
    passed: bool
    format_ok: bool
    syntax_ok: bool
    reason: str


@dataclass
class RLOOConfig:
    """Configuration for a reproducible RLOO probe or training run."""

    task: RLOOTask
    parent_ckpt: Path
    tokenizer_path: Path
    data_path: Path
    run_dir: Path
    wasm_path: Path = DEFAULT_LUA_WASM
    worker_path: Path = DEFAULT_LUA_WORKER
    seed: int = 1729
    prompts_per_step: int = 8
    group_size: int = 8
    steps: int = 60
    max_prompts: int = 4096
    max_new_tokens: int | None = None
    temperature: float = 0.8
    top_p: float = 0.95
    peak_lr: float = 1e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 6
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    kl_coeff: float = 0.02
    format_reward: float = 0.05
    syntax_reward: float = 0.15
    score_microbatch_size: int = 8
    wasm_workers: int = 16
    wasm_timeout_s: float = 2.0
    lua_sft_intents: tuple[str, ...] = ("implement", "fix", "edit", "predict", "test")
    save_every: int = 20
    probe_every: int = 20
    probe_only: bool = False
    probe_prompts: int = 64
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16: bool | None = None
    kernel_backend: str = "torch"

    def to_serializable_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for key in ("parent_ckpt", "tokenizer_path", "data_path", "run_dir", "wasm_path", "worker_path"):
            if d[key] is not None:
                d[key] = str(d[key])
        d["lua_sft_intents"] = list(self.lua_sft_intents)
        return d


# ---------------------------------------------------------------------------
# Verifiable prompt loaders (strictly train-only)
# ---------------------------------------------------------------------------


def _iter_jsonl_file(path: Path):
    if path.suffix == ".zst":
        import zstandard as zstd

        with path.open("rb") as raw_fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(raw_fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    if line.strip():
                        yield json.loads(line)
    else:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def load_lua_exec_prompts(
    data_path: Path,
    tokenizer: Tokenizer,
    *,
    max_prompts: int = 4096,
    max_new_tokens: int = 12,
    max_seq_len: int = 2048,
    seed: int = 1729,
) -> list[RLOOPrompt]:
    """Load stratified train-only Lua 5.4 execution prompts from `.jsonl` or `.jsonl.zst`."""
    if data_path.is_dir():
        files = sorted(
            [p for p in data_path.glob("single_*.jsonl*") if p.is_file()]
            or [p for p in data_path.glob("*.jsonl*") if p.is_file() and "pairs" not in p.name]
        )
    else:
        files = [data_path]
    if not files:
        raise FileNotFoundError(f"No lua_exec JSONL files found under {data_path}")

    # Collect up to a balanced pool per family (strictly excluding val_id / test_ood)
    per_family_cap = max(128, (max_prompts // 6) + 256)
    by_family: dict[str, list[dict[str, Any]]] = {}
    for fp in files:
        for row in _iter_jsonl_file(fp):
            split = str(row.get("split", "train"))
            if split in ("val", "val_id", "val_pairs", "test", "test_ood", "dev"):
                raise ValueError(f"Refusing to load evaluation split {split!r} from {fp} into RL training")
            if "prompt" not in row or "answer" not in row:
                continue
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            fam = str(row.get("family") or meta.get("family") or "all")
            bucket_name = str(row.get("bucket") or meta.get("bucket") or "")
            bucket = by_family.setdefault(fam, [])
            if len(bucket) < per_family_cap:
                bucket.append({**row, "_family": fam, "_bucket": bucket_name})
        if len(by_family) >= 6 and all(len(v) >= per_family_cap for v in by_family.values()):
            break

    rng = random.Random(seed)
    families = sorted(by_family.keys())
    for f in families:
        rng.shuffle(by_family[f])

    # Round-robin stratify across families
    selected: list[RLOOPrompt] = []
    idx = 0
    while len(selected) < max_prompts:
        added = False
        for f in families:
            if idx < len(by_family[f]):
                row = by_family[f][idx]
                pids = list(tokenizer.encode(row["prompt"], add_special_tokens=False).ids)
                if pids and len(pids) + max_new_tokens <= max_seq_len:
                    selected.append(
                        RLOOPrompt(
                            id=f"lua_exec_{f}_{len(selected):05d}",
                            task="lua_exec",
                            category=f,
                            prompt_ids=pids,
                            max_new_tokens=max_new_tokens,
                            meta={
                                "answer": str(row["answer"]).strip(),
                                "bucket": str(row.get("_bucket", row.get("bucket", ""))),
                                "family": str(row.get("_family", f)),
                            },
                        )
                    )
                added = True
                if len(selected) >= max_prompts:
                    break
        if not added:
            break
        idx += 1

    rng.shuffle(selected)
    if not selected:
        raise ValueError(f"No valid lua_exec prompts loaded from {data_path}")
    return selected


def load_lua_sft_prompts(
    data_root: Path,
    tokenizer: Tokenizer,
    *,
    intents: tuple[str, ...] = ("implement", "fix", "edit", "predict", "test"),
    max_new_tokens: int = 256,
    max_seq_len: int = 1024,
    seed: int = 1729,
) -> list[RLOOPrompt]:
    """Load verified train-only v9 Lua SFT tasks paired with their `checks.jsonl` fixtures."""
    folder = data_root / "lua_sft" / "candidates_1000" if (data_root / "lua_sft").is_dir() else data_root
    manifest_path = folder / "manifest.json"
    records_path = folder / "records.jsonl"
    checks_path = folder / "checks.jsonl"
    if not (manifest_path.is_file() and records_path.is_file() and checks_path.is_file()):
        raise FileNotFoundError(f"Missing manifest/records/checks in {folder}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha_map = manifest.get("sha256", {})
    for name, path in (("records.jsonl", records_path), ("checks.jsonl", checks_path)):
        expected = sha_map.get(name)
        if expected and sha256_file(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}")

    records = [json.loads(l) for l in records_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    checks = {
        c["id"]: c for c in (json.loads(l) for l in checks_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    allowed = set(intents)
    prompts: list[RLOOPrompt] = []
    for rec in records:
        if rec.get("split") != "train":
            raise ValueError(f"Refusing non-train record {rec.get('id')!r} (split={rec.get('split')!r})")
        intent = str(rec["primary_intent"])
        if intent not in allowed:
            continue
        rid = str(rec["id"])
        chk = checks[rid]
        msgs = rec["messages"]
        assert msgs[-1]["role"] == "assistant"
        _, pids = encode_prompt_prefix(rid, msgs[:-1], tokenizer)
        cap = min(max_new_tokens, 64) if intent == "predict" else max_new_tokens
        if len(pids) + cap > max_seq_len:
            continue
        prompts.append(
            RLOOPrompt(
                id=rid,
                task="lua_sft",
                category=intent,
                prompt_ids=pids,
                max_new_tokens=cap,
                meta={
                    "primary_intent": intent,
                    "output_format": str(rec.get("output_format", "code")),
                    "gold_answer": str(msgs[-1]["content"]),
                    "user_prompt": str(msgs[-2]["content"]),
                    "check": chk,
                },
            )
        )

    rng = random.Random(seed)
    rng.shuffle(prompts)
    if not prompts:
        raise ValueError(f"No verifiable lua_sft prompts loaded from {folder}")
    return prompts


# ---------------------------------------------------------------------------
# Exact verifiable reward grading
# ---------------------------------------------------------------------------


def grade_lua_exec_rollout(
    prompt: RLOOPrompt,
    raw_text: str,
    eos_hit: bool,
) -> tuple[float, bool, bool, bool, str]:
    """Exact binary {0, 1} verifier for zero-CoT Lua 5.4 execution."""
    if not eos_hit:
        return 0.0, False, False, False, "cap_hit"
    cleaned = raw_text.strip()
    if not cleaned or "\n" in cleaned:
        return 0.0, False, False, False, "multiline_or_empty"
    if cleaned == prompt.meta["answer"]:
        return 1.0, True, True, True, "exact_match"
    return 0.0, False, True, True, "wrong_value"


def grade_lua_sft_rollout(
    prompt: RLOOPrompt,
    raw_text: str,
    eos_hit: bool,
    *,
    wasm_path: Path = DEFAULT_LUA_WASM,
    worker_path: Path = DEFAULT_LUA_WORKER,
    timeout_s: float = 2.0,
    format_reward: float = 0.05,
    syntax_reward: float = 0.15,
) -> tuple[float, bool, bool, bool, str]:
    """Strict format + isolated Lua 5.4 WASM verifier for train-only v9 Lua tasks."""
    if not eos_hit:
        return 0.0, False, False, False, "cap_hit"

    intent = prompt.meta["primary_intent"]
    output_format = prompt.meta["output_format"]
    chk = prompt.meta["check"]

    if intent == "predict":
        if not raw_text or not raw_text.strip():
            return 0.0, False, False, False, "empty_answer"
        if CONTROL_RE.search(raw_text) or "```" in raw_text:
            return 0.0, False, False, False, "format_violation"
        if raw_text.strip() == prompt.meta["gold_answer"].strip():
            return 1.0, True, True, True, "passed"
        return format_reward, False, True, True, "stdout_mismatch"

    code, fmt_err = _extract_lua_code(raw_text, output_format)
    if fmt_err is not None or code is None:
        return 0.0, False, False, False, fmt_err or "format_error"

    if intent in ("implement", "fix", "edit") and _FORBIDDEN_LUA_REBIND_RE.search(code):
        return 0.0, False, False, False, "forbidden_rebind"

    syn_status, syn_msg = _check_lua_syntax(code, wasm_path, worker_path, timeout_s)
    if syn_status == "infra_unavailable":
        raise RuntimeError(f"Lua WASM verifier unavailable: {syn_msg}")
    if syn_status != "ok":
        return format_reward, False, True, False, f"syntax:{syn_status}"

    if intent == "test":
        if "assert" not in code:
            return format_reward, False, True, True, "missing_assert"
        ref_code = str(chk["reference"])
        alt_code = str(chk["alternate"])
        mut_code = str(chk["mutant"])
        m_fn = re.search(r"\bfunction\s+([A-Za-z_]\w*)\s*\(", ref_code)
        entry_name = m_fn.group(1) if m_fn else None
        if entry_name is not None:
            st_ref, msg_ref = _run_lua_tests_against_impl(ref_code, entry_name, code, wasm_path, worker_path, timeout_s)
            if st_ref != "ok":
                return syntax_reward, False, True, True, f"test_ref_{st_ref}:{msg_ref[:60]}"
            st_alt, msg_alt = _run_lua_tests_against_impl(alt_code, entry_name, code, wasm_path, worker_path, timeout_s)
            if st_alt != "ok":
                return syntax_reward, False, True, True, f"test_alt_{st_alt}:{msg_alt[:60]}"
            st_mut, msg_mut = _run_lua_tests_against_impl(mut_code, entry_name, code, wasm_path, worker_path, timeout_s)
            if st_mut != "error" or "assert" not in msg_mut.lower():
                return syntax_reward, False, True, True, "test_mutant_survived"
            return 1.0, True, True, True, "passed"
        # Fallback if entry_name cannot be parsed
        st_ref, _ = run_lua_wasm(ref_code + "\n" + code, wasm_path, worker_path=worker_path, timeout_s=timeout_s)
        st_alt, _ = run_lua_wasm(alt_code + "\n" + code, wasm_path, worker_path=worker_path, timeout_s=timeout_s)
        st_mut, msg_mut = run_lua_wasm(mut_code + "\n" + code, wasm_path, worker_path=worker_path, timeout_s=timeout_s)
        if st_ref == "ok" and st_alt == "ok" and st_mut == "error" and "assert" in msg_mut.lower():
            return 1.0, True, True, True, "passed"
        return syntax_reward, False, True, True, "test_failed"

    # implement / fix / edit
    exec_code = f"local M=(function()\n{code}\nend)()" if prompt.id == "I30" else code
    tests_src = str(chk["tests"])
    extra_probe = chk.get("additional_lua_fresh_state")
    if isinstance(extra_probe, str) and extra_probe.strip():
        tests_src = tests_src + "\n" + extra_probe

    harness = _LUA_SAFE_RESTORE_PREAMBLE + exec_code + _LUA_SAFE_RESTORE_POST + tests_src + "\n"
    st, msg = run_lua_wasm(harness, wasm_path, worker_path=worker_path, timeout_s=timeout_s)
    if st == "infra_unavailable":
        raise RuntimeError(f"Lua WASM verifier unavailable: {msg}")
    if st == "ok":
        return 1.0, True, True, True, "passed"
    return syntax_reward, False, True, True, f"lua_{st}:{msg[:60]}"


# ---------------------------------------------------------------------------
# Batched KV-cached rollout sampling
# ---------------------------------------------------------------------------


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `[B]` next tokens and return `(token_ids, token_log_probs)` from FP32 distribution."""
    logits_f = logits.float()
    if temperature <= 0.0:
        log_probs = F.log_softmax(logits_f, dim=-1)
        tok = logits_f.argmax(dim=-1)
        tok_lp = log_probs.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
        return tok, tok_lp

    scaled = logits_f / float(temperature)
    log_probs = F.log_softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        mask = cumprobs - probs > top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        filt_probs = F.softmax(sorted_logits, dim=-1)
        sampled_pos = torch.multinomial(filt_probs, num_samples=1)
        tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
    else:
        probs = F.softmax(scaled, dim=-1)
        tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

    # Record exact log-prob under the model's unmasked temperature=1 policy distribution!
    policy_lp = F.log_softmax(logits_f, dim=-1).gather(-1, tok.unsqueeze(-1)).squeeze(-1)
    return tok, policy_lp


def _broadcast_trapdoor_cache(cache_1: Any, batch_size: int, device: torch.device) -> Any:
    """Broadcast a batch_size=1 Trapdoor24KVCache to batch_size=G after prompt prefill."""
    cache_g = cache_1.__class__(
        cache_1.cfg,
        batch_size=batch_size,
        max_seq_len=cache_1.max_seq_len,
        dtype=cache_1.dtype,
        device=device,
    )
    seq_len = cache_1.seq_len
    for b in range(cache_1.n_banks):
        cache_g.k_banks[b][:, :, :seq_len, :].copy_(cache_1.k_banks[b][:, :, :seq_len, :].expand(batch_size, -1, -1, -1))
        cache_g.v_banks[b][:, :, :seq_len, :].copy_(cache_1.v_banks[b][:, :, :seq_len, :].expand(batch_size, -1, -1, -1))
    cache_g.seq_len = seq_len
    return cache_g


@torch.no_grad()
def sample_group_batched(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: RLOOPrompt,
    *,
    group_size: int,
    temperature: float,
    top_p: float,
    eos_id: int,
    device: torch.device,
    use_bf16: bool,
) -> list[tuple[list[int], bool, str, float]]:
    """Prefill prompt once (B=1), broadcast KV cache to B=G, and decode G rollouts in parallel."""
    was_training = model.training
    model.eval()
    eval_kw = evaluation_kwargs(model)
    cache_dtype = torch.bfloat16 if use_bf16 else torch.float32
    prompt_len = len(prompt.prompt_ids)
    cap = prompt.max_new_tokens

    # Prefill B=1
    x0 = torch.tensor([prompt.prompt_ids], dtype=torch.long, device=device)
    if getattr(model, "ARCH", None) == "trapdoor24":
        cache_1 = model.make_cache(batch_size=1, max_seq_len=prompt_len + cap, dtype=cache_dtype, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h0, _ = final_hidden(model, x0, cache=cache_1, use_flex_mask=False, **eval_kw)
            logits0 = F.linear(h0[:, -1], model.tok_emb.weight)  # [1, V]
        cache_g = _broadcast_trapdoor_cache(cache_1, group_size, device) if group_size > 1 else cache_1
        logits = logits0.expand(group_size, -1)
    else:
        cache_g = model.make_cache(
            batch_size=group_size, max_seq_len=prompt_len + cap, dtype=cache_dtype, device=device, **eval_kw
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h0, _ = final_hidden(model, x0.expand(group_size, -1), cache=cache_g, **eval_kw)
            logits = F.linear(h0[:, -1], model.tok_emb.weight)

    finished = torch.zeros(group_size, dtype=torch.bool, device=device)
    emitted_cols: list[list[int]] = [[] for _ in range(group_size)]
    lp_sums = [0.0 for _ in range(group_size)]
    eos_hits = [False for _ in range(group_size)]

    for step in range(cap):
        tok, tok_lp = _sample_next_token(logits, temperature=temperature, top_p=top_p)
        tok_list = tok.tolist()
        lp_list = tok_lp.tolist()
        for g in range(group_size):
            if not finished[g]:
                tid = int(tok_list[g])
                emitted_cols[g].append(tid)
                lp_sums[g] += float(lp_list[g])
                if tid == eos_id:
                    eos_hits[g] = True
                    finished[g] = True
        if bool(finished.all().item()) or step + 1 >= cap:
            break
        # Feed next tokens (finished lanes feed eos_id harmlessly)
        next_x = torch.where(finished, torch.full_like(tok, eos_id), tok).unsqueeze(1)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if getattr(model, "ARCH", None) == "trapdoor24":
                h_next, _ = final_hidden(model, next_x, cache=cache_g, use_flex_mask=False, **eval_kw)
            else:
                h_next, _ = final_hidden(model, next_x, cache=cache_g, **eval_kw)
            logits = F.linear(h_next[:, -1], model.tok_emb.weight)

    if was_training:
        model.train()

    results: list[tuple[list[int], bool, str, float]] = []
    for g in range(group_size):
        gids = emitted_cols[g]
        hit = eos_hits[g]
        ans_ids = gids[:-1] if hit else gids
        raw_text = tokenizer.decode(ans_ids, skip_special_tokens=False)
        results.append((gids, hit, raw_text, lp_sums[g]))
    return results


# ---------------------------------------------------------------------------
# Differentiable RLOO + Reference KL computation
# ---------------------------------------------------------------------------


def compute_rloo_advantages(rewards: list[float]) -> list[float]:
    """Exact leave-one-out advantages A_i = r_i - mean_{j != i} r_j (zeros if uniform)."""
    g = len(rewards)
    if g < 2:
        return [0.0] * g
    if max(rewards) - min(rewards) < 1e-12:
        return [0.0] * g
    total = sum(rewards)
    denom = float(g - 1)
    return [r - (total - r) / denom for r in rewards]


def _score_rollout_batch(
    model: torch.nn.Module,
    items: list[GradedRollout],
    *,
    pad_id: int,
    device: torch.device,
    use_bf16: bool,
    fwd_kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(token_log_probs [B, max_gen], valid_mask [B, max_gen])` with gradients."""
    seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    gen_lens: list[int] = []
    for it in items:
        assert len(it.gen_ids) >= 1
        seqs.append(it.prompt_ids + it.gen_ids[:-1])
        prompt_lens.append(len(it.prompt_ids))
        gen_lens.append(len(it.gen_ids))

    max_seq = max(len(s) for s in seqs)
    max_gen = max(gen_lens)
    bsz = len(items)

    inp = torch.full((bsz, max_seq), pad_id, dtype=torch.long, device=device)
    tgt = torch.zeros((bsz, max_gen), dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_gen), dtype=torch.bool, device=device)
    for i, (s, it) in enumerate(zip(seqs, items, strict=True)):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        gl = len(it.gen_ids)
        tgt[i, :gl] = torch.tensor(it.gen_ids, dtype=torch.long, device=device)
        mask[i, :gl] = True

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        hidden, _ = final_hidden(model, inp, **fwd_kwargs)

    # Gather hidden states aligned with completion targets (index prompt_len - 1 .. prompt_len + gen_len - 2)
    pos_idx = torch.zeros((bsz, max_gen), dtype=torch.long, device=device)
    for i, (pl, gl) in enumerate(zip(prompt_lens, gen_lens, strict=True)):
        pos_idx[i, :gl] = torch.arange(pl - 1, pl - 1 + gl, dtype=torch.long, device=device)

    gathered_h = hidden.gather(1, pos_idx.unsqueeze(-1).expand(-1, -1, hidden.size(-1)))
    logits = F.linear(gathered_h, model.tok_emb.weight)  # [B, max_gen, V]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return tok_lp * mask.float(), mask


def _grade_rollouts_parallel(
    cfg: RLOOConfig,
    prompts_and_raw: list[tuple[RLOOPrompt, list[int], bool, str, float]],
    executor: ThreadPoolExecutor | None,
) -> list[GradedRollout]:
    def _grade_one(item: tuple[RLOOPrompt, list[int], bool, str, float]) -> GradedRollout:
        pr, gids, eos_hit, raw_text, lp_sum = item
        if pr.task == "lua_exec":
            rew, passed, fmt_ok, syn_ok, reason = grade_lua_exec_rollout(pr, raw_text, eos_hit)
        else:
            rew, passed, fmt_ok, syn_ok, reason = grade_lua_sft_rollout(
                pr,
                raw_text,
                eos_hit,
                wasm_path=cfg.wasm_path,
                worker_path=cfg.worker_path,
                timeout_s=cfg.wasm_timeout_s,
                format_reward=cfg.format_reward,
                syntax_reward=cfg.syntax_reward,
            )
        return GradedRollout(
            prompt_id=pr.id,
            category=pr.category,
            prompt_ids=pr.prompt_ids,
            gen_ids=gids,
            eos_hit=eos_hit,
            raw_text=raw_text,
            rollout_logp_sum=lp_sum,
            reward=rew,
            passed=passed,
            format_ok=fmt_ok,
            syntax_ok=syn_ok,
            reason=reason,
        )

    if executor is not None and cfg.task == "lua_sft":
        return list(executor.map(_grade_one, prompts_and_raw))
    return [_grade_one(it) for it in prompts_and_raw]


# ---------------------------------------------------------------------------
# Main entry point: probe-only OR full RLOO training
# ---------------------------------------------------------------------------


def run_rloo(cfg: RLOOConfig) -> dict[str, Any]:
    """Run verifiable RLOO probe or training on a frozen Project Hula checkpoint."""
    parent_path = cfg.parent_ckpt.resolve()
    run_dir = cfg.run_dir.resolve()
    if run_dir == parent_path.parent:
        raise ValueError("run_dir must be distinct from the parent checkpoint directory")

    device = torch.device(cfg.device)
    use_bf16 = (device.type == "cuda") if cfg.use_bf16 is None else bool(cfg.use_bf16)

    tokenizer = Tokenizer.from_file(str(cfg.tokenizer_path))
    eos_id, pad_id, _, _ = special_token_ids(tokenizer)
    tokenizer_sha = sha256_file(cfg.tokenizer_path)
    parent_sha = sha256_file(cfg.parent_ckpt)
    code_rev = _git_revision()

    model, parent_ckpt = load_model_from_ckpt(
        cfg.parent_ckpt, device=device, kernel_backend=cfg.kernel_backend
    )
    if model.cfg.vocab_size != tokenizer.get_vocab_size():
        raise ValueError(f"Vocab mismatch: model={model.cfg.vocab_size} vs tokenizer={tokenizer.get_vocab_size()}")

    arch = detect_arch(parent_ckpt)
    model_cfg_dict = dict(parent_ckpt["model_config"])
    parent_tokens_seen = int(parent_ckpt.get("tokens_seen", 0))
    parent_flops = float(parent_ckpt.get("cumulative_flops", 0.0))
    lb_snapshot = _snapshot_load_balance_buffers(model)
    fwd_kwargs = _train_forward_kwargs(model)

    default_cap = 12 if cfg.task == "lua_exec" else 256
    cap = default_cap if cfg.max_new_tokens is None else int(cfg.max_new_tokens)

    if cfg.task == "lua_exec":
        prompts = load_lua_exec_prompts(
            cfg.data_path,
            tokenizer,
            max_prompts=cfg.max_prompts,
            max_new_tokens=cap,
            max_seq_len=model.cfg.max_seq_len,
            seed=cfg.seed,
        )
    else:
        prompts = load_lua_sft_prompts(
            cfg.data_path,
            tokenizer,
            intents=cfg.lua_sft_intents,
            max_new_tokens=cap,
            max_seq_len=min(1024, model.cfg.max_seq_len),
            seed=cfg.seed,
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    gpu_mon = GpuMonitor()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(device)

    executor = ThreadPoolExecutor(max_workers=max(1, cfg.wasm_workers)) if cfg.task == "lua_sft" else None

    try:
        # ------------------------------------------------------------------
        # Mode A: Probe-only (measure greedy, sampled pass@G, mixed groups, logp parity)
        # ------------------------------------------------------------------
        if cfg.probe_only:
            t0 = time.perf_counter()
            probe_set = prompts[: min(cfg.probe_prompts, len(prompts))]
            greedy_raw: list[tuple[RLOOPrompt, list[int], bool, str, float]] = []
            sampled_raw: list[tuple[RLOOPrompt, list[int], bool, str, float]] = []
            for pr in probe_set:
                g1 = sample_group_batched(
                    model, tokenizer, pr, group_size=1, temperature=0.0, top_p=1.0,
                    eos_id=eos_id, device=device, use_bf16=use_bf16,
                )
                greedy_raw.append((pr, *g1[0]))
                gk = sample_group_batched(
                    model, tokenizer, pr, group_size=cfg.group_size, temperature=cfg.temperature, top_p=cfg.top_p,
                    eos_id=eos_id, device=device, use_bf16=use_bf16,
                )
                for item in gk:
                    sampled_raw.append((pr, *item))

            greedy_graded = _grade_rollouts_parallel(cfg, greedy_raw, executor)
            sampled_graded = _grade_rollouts_parallel(cfg, sampled_raw, executor)

            # Check cached-rollout vs uncached-rescore log-prob parity on first 8 rollouts
            parity_subset = sampled_graded[: min(8, len(sampled_graded))]
            with torch.no_grad():
                rescore_lp, _ = _score_rollout_batch(
                    model, parity_subset, pad_id=pad_id, device=device, use_bf16=use_bf16, fwd_kwargs=fwd_kwargs
                )
            rescore_sums = rescore_lp.sum(dim=-1).tolist()
            max_lp_diff = max(
                abs(r.rollout_logp_sum - float(rs)) for r, rs in zip(parity_subset, rescore_sums, strict=True)
            ) if parity_subset else 0.0

            mixed_pass = 0
            mixed_reward = 0
            pass_at_g = 0
            all_pass = 0
            all_fail = 0
            by_cat: dict[str, dict[str, int]] = {}
            for i, pr in enumerate(probe_set):
                grp = sampled_graded[i * cfg.group_size : (i + 1) * cfg.group_size]
                n_pass = sum(1 for x in grp if x.passed)
                rews = [x.reward for x in grp]
                if 0 < n_pass < cfg.group_size:
                    mixed_pass += 1
                if max(rews) - min(rews) > 1e-8:
                    mixed_reward += 1
                if n_pass > 0:
                    pass_at_g += 1
                if n_pass == cfg.group_size:
                    all_pass += 1
                if n_pass == 0:
                    all_fail += 1
                c = by_cat.setdefault(pr.category, {"n": 0, "greedy_pass": 0, "pass_at_g": 0, "mixed_pass": 0, "mixed_reward": 0})
                c["n"] += 1
                c["greedy_pass"] += int(greedy_graded[i].passed)
                c["pass_at_g"] += int(n_pass > 0)
                c["mixed_pass"] += int(0 < n_pass < cfg.group_size)
                c["mixed_reward"] += int(max(rews) - min(rews) > 1e-8)

            summary = {
                "mode": "rloo_probe",
                "task": cfg.task,
                "parent_ckpt": str(cfg.parent_ckpt),
                "parent_ckpt_sha256": parent_sha,
                "n_prompts": len(probe_set),
                "group_size": cfg.group_size,
                "temperature": cfg.temperature,
                "greedy_pass_rate": sum(1 for x in greedy_graded if x.passed) / len(greedy_graded),
                "greedy_format_rate": sum(1 for x in greedy_graded if x.format_ok) / len(greedy_graded),
                "greedy_eos_rate": sum(1 for x in greedy_graded if x.eos_hit) / len(greedy_graded),
                "sampled_pass_rate": sum(1 for x in sampled_graded if x.passed) / len(sampled_graded),
                "sampled_reward_mean": sum(x.reward for x in sampled_graded) / len(sampled_graded),
                "sampled_format_rate": sum(1 for x in sampled_graded if x.format_ok) / len(sampled_graded),
                "sampled_syntax_rate": sum(1 for x in sampled_graded if x.syntax_ok) / len(sampled_graded),
                "sampled_eos_rate": sum(1 for x in sampled_graded if x.eos_hit) / len(sampled_graded),
                "pass_at_g_rate": pass_at_g / len(probe_set),
                "mixed_pass_groups": mixed_pass,
                "mixed_pass_frac": mixed_pass / len(probe_set),
                "mixed_reward_groups": mixed_reward,
                "mixed_reward_frac": mixed_reward / len(probe_set),
                "all_pass_groups": all_pass,
                "all_fail_groups": all_fail,
                "logp_parity_max_diff": max_lp_diff,
                "top_reasons": Counter(x.reason for x in sampled_graded).most_common(12),
                "by_category": by_cat,
                "elapsed_s": time.perf_counter() - t0,
                **gpu_mon.sample(),
            }
            (run_dir / "probe_summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            return summary

        # ------------------------------------------------------------------
        # Mode B: Full RLOO training with frozen reference KL
        # ------------------------------------------------------------------
        ref_model: torch.nn.Module | None = None
        if cfg.kl_coeff > 0.0:
            ref_model = copy.deepcopy(model).to(device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

        if hasattr(model, "param_groups"):
            groups = model.param_groups(cfg.weight_decay)
        else:
            groups = [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": cfg.weight_decay}]
        optimizer = torch.optim.AdamW(groups, lr=cfg.peak_lr, betas=(cfg.beta1, cfg.beta2))

        # Fixed probe prompts for routing telemetry
        class _ProbeStub:
            def __init__(self, pids: list[int]) -> None:
                self.prompt_ids = pids

        routing_probes = [_ProbeStub(pr.prompt_ids) for pr in prompts[:8]]

        logger = TelemetryLogger(
            run_dir,
            {
                "mode": "rloo",
                "task": cfg.task,
                "rloo_config": cfg.to_serializable_dict(),
                "parent_ckpt_sha256": parent_sha,
                "tokenizer_sha256": tokenizer_sha,
                "n_pool_prompts": len(prompts),
                "code_revision": code_rev,
            },
        )

        def _save_rloo_ckpt(path: Path, cur_step: int, stats: dict[str, Any]) -> None:
            rloo_state = {
                "format_version": RLOO_FORMAT_VERSION,
                "task": cfg.task,
                "parent_ckpt_path": str(cfg.parent_ckpt),
                "parent_ckpt_sha256": parent_sha,
                "tokenizer_sha256": tokenizer_sha,
                "code_revision": code_rev,
                "rloo_config": cfg.to_serializable_dict(),
                "stage_step": cur_step,
                "stats": stats,
            }
            save_checkpoint(
                path,
                model,
                optimizer,
                {
                    "model": model_cfg_dict,
                    "train": {
                        "stage": f"rloo_{cfg.task}",
                        "tokenizer_sha256": tokenizer_sha,
                        "parent_ckpt_sha256": parent_sha,
                        "rloo_config": cfg.to_serializable_dict(),
                    },
                },
                step=cur_step,
                tokens_seen=parent_tokens_seen,
                cumulative_flops=parent_flops,
                arch=arch,
                posttrain_state=rloo_state,
                extra_payload={"tokenizer_sha256": tokenizer_sha},
            )

        t_run = time.perf_counter()
        prompt_cursor = 0
        order = list(range(len(prompts)))
        rng = random.Random(cfg.seed + 1)

        total_updates = 0
        total_skipped = 0
        total_rollouts = 0
        total_gen_tokens = 0
        reward_hist: list[float] = []
        pass_hist: list[float] = []

        try:
            if cfg.probe_every > 0:
                p0 = measure_expert_usage_unpadded(model, routing_probes, device, use_bf16)  # type: ignore[arg-type]
                if p0:
                    logger.log_eval({"step": 0, **p0})

            for step in range(1, cfg.steps + 1):
                t_step = time.perf_counter()
                batch_prompts: list[RLOOPrompt] = []
                for _ in range(cfg.prompts_per_step):
                    if prompt_cursor >= len(order):
                        rng.shuffle(order)
                        prompt_cursor = 0
                    batch_prompts.append(prompts[order[prompt_cursor]])
                    prompt_cursor += 1

                # 1. Batched rollout sampling
                t_gen = time.perf_counter()
                raw_rollouts: list[tuple[RLOOPrompt, list[int], bool, str, float]] = []
                for pr in batch_prompts:
                    gk = sample_group_batched(
                        model,
                        tokenizer,
                        pr,
                        group_size=cfg.group_size,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        eos_id=eos_id,
                        device=device,
                        use_bf16=use_bf16,
                    )
                    for item in gk:
                        raw_rollouts.append((pr, *item))
                gen_s = time.perf_counter() - t_gen

                # 2. Verifiable reward grading (parallel WASM for lua_sft)
                t_grade = time.perf_counter()
                graded = _grade_rollouts_parallel(cfg, raw_rollouts, executor)
                grade_s = time.perf_counter() - t_grade

                # 3. Compute per-group RLOO advantages and collect active (non-uniform) groups
                active_items: list[tuple[GradedRollout, float]] = []
                mixed_groups = 0
                mixed_pass_groups = 0
                for i in range(len(batch_prompts)):
                    grp = graded[i * cfg.group_size : (i + 1) * cfg.group_size]
                    rews = [x.reward for x in grp]
                    advs = compute_rloo_advantages(rews)
                    n_pass = sum(1 for x in grp if x.passed)
                    if 0 < n_pass < cfg.group_size:
                        mixed_pass_groups += 1
                    if any(abs(a) > 1e-12 for a in advs):
                        mixed_groups += 1
                        for x, a in zip(grp, advs, strict=True):
                            active_items.append((x, a))

                n_rollouts = len(graded)
                total_rollouts += n_rollouts
                total_gen_tokens += sum(len(x.gen_ids) for x in graded)
                mean_reward = sum(x.reward for x in graded) / n_rollouts
                pass_rate = sum(1 for x in graded if x.passed) / n_rollouts
                fmt_rate = sum(1 for x in graded if x.format_ok) / n_rollouts
                syn_rate = sum(1 for x in graded if x.syntax_ok) / n_rollouts
                eos_rate = sum(1 for x in graded if x.eos_hit) / n_rollouts
                mean_len = sum(len(x.gen_ids) for x in graded) / n_rollouts
                reward_hist.append(mean_reward)
                pass_hist.append(pass_rate)

                lr = cosine_lr_at_step(
                    step - 1,
                    warmup_steps=cfg.warmup_steps,
                    total_steps=cfg.steps,
                    peak_lr=cfg.peak_lr,
                    min_lr_ratio=cfg.min_lr_ratio,
                )

                pg_loss_val = 0.0
                kl_val = 0.0
                grad_norm = 0.0
                g_norms: dict[str, float] = {}
                updated = False

                if active_items:
                    model.train()
                    for grp_opt in optimizer.param_groups:
                        grp_opt["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)

                    denom = float(n_rollouts)  # Normalize across full batch of B * G rollouts
                    for start in range(0, len(active_items), cfg.score_microbatch_size):
                        chunk = active_items[start : start + cfg.score_microbatch_size]
                        chunk_rollouts = [c[0] for c in chunk]
                        adv_t = torch.tensor([c[1] for c in chunk], dtype=torch.float32, device=device)

                        tok_lp, mask = _score_rollout_batch(
                            model,
                            chunk_rollouts,
                            pad_id=pad_id,
                            device=device,
                            use_bf16=use_bf16,
                            fwd_kwargs=fwd_kwargs,
                        )
                        lengths = mask.float().sum(dim=-1).clamp_min(1.0)
                        mean_lp_per_seq = tok_lp.sum(dim=-1) / lengths
                        pg_term = -(adv_t * mean_lp_per_seq).sum() / denom

                        kl_term = torch.zeros((), dtype=torch.float32, device=device)
                        if ref_model is not None and cfg.kl_coeff > 0.0:
                            with torch.no_grad():
                                ref_lp, _ = _score_rollout_batch(
                                    ref_model,
                                    chunk_rollouts,
                                    pad_id=pad_id,
                                    device=device,
                                    use_bf16=use_bf16,
                                    fwd_kwargs=fwd_kwargs,
                                )
                            # Schulman k3 KL estimator: exp(logp_ref - logp_pi) - (logp_ref - logp_pi) - 1 >= 0
                            log_ratio = (ref_lp - tok_lp).clamp(-20.0, 20.0)
                            kl_tok = (torch.exp(log_ratio) - log_ratio - 1.0) * mask.float()
                            kl_per_seq = kl_tok.sum(dim=-1) / lengths
                            kl_term = kl_per_seq.sum() / denom

                        loss = pg_term + cfg.kl_coeff * kl_term
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Nonfinite RLOO loss at step {step}: {loss.item()}")
                        loss.backward()
                        pg_loss_val += float(pg_term.detach().item())
                        kl_val += float(kl_term.detach().item())

                    grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    grad_norm = float(grad_norm_t.item())
                    if not math.isfinite(grad_norm):
                        raise RuntimeError(f"Nonfinite grad_norm at step {step}: {grad_norm}")
                    g_norms = compute_group_grad_norms(model)
                    optimizer.step()
                    _assert_load_balance_unchanged(model, lb_snapshot)
                    for name, p in model.named_parameters():
                        if not torch.isfinite(p).all():
                            raise RuntimeError(f"Nonfinite parameter {name!r} after RLOO step {step}")
                    total_updates += 1
                    updated = True
                else:
                    total_skipped += 1

                step_s = time.perf_counter() - t_step
                logger.log_step(
                    {
                        "step": step,
                        "lr": lr,
                        "reward_mean": mean_reward,
                        "pass_rate": pass_rate,
                        "format_rate": fmt_rate,
                        "syntax_rate": syn_rate,
                        "eos_rate": eos_rate,
                        "mean_len": mean_len,
                        "mixed_groups": mixed_groups,
                        "mixed_pass_groups": mixed_pass_groups,
                        "updated": int(updated),
                        "pg_loss": pg_loss_val,
                        "kl_k3": kl_val,
                        "grad_norm": grad_norm,
                        "gen_s": gen_s,
                        "grade_s": grade_s,
                        "step_s": step_s,
                        **{f"grad_{k}": v for k, v in g_norms.items()},
                        **gpu_mon.sample(),
                    }
                )

                if cfg.probe_every > 0 and (step % cfg.probe_every == 0 or step == cfg.steps):
                    pr_metrics = measure_expert_usage_unpadded(model, routing_probes, device, use_bf16)  # type: ignore[arg-type]
                    if pr_metrics:
                        logger.log_eval({"step": step, **pr_metrics})

                if cfg.save_every > 0 and step % cfg.save_every == 0 and step < cfg.steps:
                    snap_stats = {"total_updates": total_updates, "total_skipped": total_skipped}
                    _save_rloo_ckpt(run_dir / f"ckpt_step_{step:04d}.pt", step, snap_stats)
                    _save_rloo_ckpt(run_dir / "ckpt_latest.pt", step, snap_stats)

            final_stats = {
                "total_updates": total_updates,
                "total_skipped": total_skipped,
                "total_rollouts": total_rollouts,
                "total_gen_tokens": total_gen_tokens,
            }
            _save_rloo_ckpt(run_dir / "ckpt_final.pt", cfg.steps, final_stats)
            _save_rloo_ckpt(run_dir / "ckpt_latest.pt", cfg.steps, final_stats)
        finally:
            logger.close()

        k_win = min(10, len(reward_hist))
        summary = {
            "mode": "rloo",
            "task": cfg.task,
            "parent_ckpt": str(cfg.parent_ckpt),
            "parent_ckpt_sha256": parent_sha,
            "final_ckpt": str(run_dir / "ckpt_final.pt"),
            "final_ckpt_sha256": sha256_file(run_dir / "ckpt_final.pt"),
            "tokenizer_sha256": tokenizer_sha,
            "code_revision": code_rev,
            "steps": cfg.steps,
            "total_updates": total_updates,
            "total_skipped": total_skipped,
            "total_rollouts": total_rollouts,
            "total_gen_tokens": total_gen_tokens,
            "first_10_reward": sum(reward_hist[:k_win]) / max(1, k_win),
            "last_10_reward": sum(reward_hist[-k_win:]) / max(1, k_win),
            "first_10_pass_rate": sum(pass_hist[:k_win]) / max(1, k_win),
            "last_10_pass_rate": sum(pass_hist[-k_win:]) / max(1, k_win),
            "load_balance_unchanged": True,
            "elapsed_s": time.perf_counter() - t_run,
            **gpu_mon.sample(),
        }
        (run_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
