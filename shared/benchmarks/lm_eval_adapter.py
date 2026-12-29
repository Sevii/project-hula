"""Native Hula checkpoint adapter for EleutherAI `lm-evaluation-harness`.

Provides exact 0-shot protocol parity with Superintelligence-1 (`arc_easy`,
`arc_challenge`, `hellaswag`, `piqa`, `winogrande`, `sciq`) across all native
Hula architectures (`mantis_turbo`, `trapdoor24`, `gecko50`, `shrew16`,
`probeloop50`, `loop30`), including optional `--depth` sweeps.

`lm-eval` is imported lazily so core Hula training dependencies stay minimal:
  uv run --with lm-eval hula-bench lm-eval --ckpt <ckpt> --tokenizer <tok>
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.benchmarks import resolve_depth_kwargs
from shared.benchmarks.sampling import decode_batch
from shared.evaluation.manifest import digest
from shared.model_api import final_hidden, supports_kwarg

DEFAULT_SI1_TASKS: tuple[str, ...] = (
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "piqa",
    "winogrande",
    "sciq",
)


class HulaLoglikelihoodEngine:
    """Model-agnostic batched loglikelihood & generation engine over any native Hula model.

    Decoupled from `lm_eval` imports so it can be unit-tested cleanly offline.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Tokenizer,
        device: torch.device,
        *,
        depth: int | None = None,
        batch_size: int = 32,
        use_bf16: bool | None = None,
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.inference = resolve_depth_kwargs(model, depth)
        self.max_length = int(model.cfg.max_seq_len)
        self.batch_size = max(1, int(batch_size))
        self.use_bf16 = (device.type == "cuda") if use_bf16 is None else bool(use_bf16)

        eos = tokenizer.token_to_id("<|eos|>")
        self.eos_id = 0 if eos is None else int(eos)
        # Right-padding token must not equal EOS (so intra-doc boundaries can't trigger if enabled).
        self.pad_id = 0 if self.eos_id != 0 else 1

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def decode_ids(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def _prepare_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """Tokenize `(context, continuation)` using exact lm-eval boundary slicing."""
        if context == "":
            ctx_ids = [self.eos_id]
            cont_ids = self.encode(continuation)
        else:
            # Handle trailing whitespace identically to lm-eval HFLM: strip trailing spaces from context
            # and prepend them to continuation so BPE merges match full-string tokenization.
            n_spaces = len(context) - len(context.rstrip(" "))
            if n_spaces > 0:
                continuation = context[-n_spaces:] + continuation
                context = context[:-n_spaces]
            whole_ids = self.encode(context + continuation)
            ctx_ids = self.encode(context)
            ctx_len = len(ctx_ids)
            cont_ids = whole_ids[ctx_len:]
            if not cont_ids:
                cont_ids = self.encode(continuation)
                whole_ids = ctx_ids + cont_ids
            ctx_ids = whole_ids[: len(whole_ids) - len(cont_ids)]

        if not cont_ids:
            return ctx_ids, []

        # Truncate from the left if `ctx + cont` exceeds max_length + 1 (since input drops final token).
        max_total = self.max_length + 1
        if len(ctx_ids) + len(cont_ids) > max_total:
            keep_ctx = max(1, max_total - len(cont_ids))
            ctx_ids = ctx_ids[-keep_ctx:]
            if len(ctx_ids) + len(cont_ids) > max_total:
                cont_ids = cont_ids[-(max_total - len(ctx_ids)) :]
        return ctx_ids, cont_ids

    @torch.inference_mode()
    def score_loglikelihoods(self, pairs: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        """Compute `(sum_logprob, is_greedy)` for each `(context, continuation)` pair."""
        encoded: list[tuple[int, list[int], list[int]]] = []
        for idx, (ctx, cont) in enumerate(pairs):
            ctx_ids, cont_ids = self._prepare_pair(ctx, cont)
            encoded.append((idx, ctx_ids, cont_ids))

        # Sort descending by total input length to minimize right-padding waste.
        encoded.sort(key=lambda item: len(item[1]) + len(item[2]), reverse=True)
        results: list[tuple[float, bool]] = [(0.0, True)] * len(pairs)

        amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        with torch.autocast(self.device.type, dtype=amp_dtype, enabled=self.use_bf16):
            for start in range(0, len(encoded), self.batch_size):
                chunk = encoded[start : start + self.batch_size]
                valid_items = [(orig_idx, ctx_ids, cont_ids) for orig_idx, ctx_ids, cont_ids in chunk if cont_ids]
                if not valid_items:
                    continue

                seqs = [(ctx_ids + cont_ids)[:-1] for _, ctx_ids, cont_ids in valid_items]
                max_len = max(len(s) for s in seqs)
                batch_x = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long, device=self.device)
                for b, s in enumerate(seqs):
                    batch_x[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)

                fwd_kw = dict(self.inference)
                if supports_kwarg(self.model.forward_hidden, "prompt_end") and "prompt_end" not in fwd_kw:
                    fwd_kw["prompt_end"] = [len(ctx_ids) - 1 for _, ctx_ids, _ in valid_items]

                hidden, _ = final_hidden(self.model, batch_x, **fwd_kw)
                logits = F.linear(hidden, self.model.tok_emb.weight)

                for b, (orig_idx, ctx_ids, cont_ids) in enumerate(valid_items):
                    c_start = len(ctx_ids) - 1
                    c_end = c_start + len(cont_ids)
                    cont_logits = logits[b, c_start:c_end].float()
                    target = torch.tensor(cont_ids, dtype=torch.long, device=self.device)
                    log_probs = F.log_softmax(cont_logits, dim=-1)
                    token_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                    greedy_ids = cont_logits.argmax(dim=-1)
                    is_greedy = bool(torch.equal(greedy_ids, target))
                    results[orig_idx] = (float(token_lp.sum().item()), is_greedy)

        return results

    @torch.inference_mode()
    def score_rolling(self, texts: list[str]) -> list[float]:
        """Compute rolling loglikelihood over arbitrary-length documents."""
        out: list[float] = []
        stride = max(1, self.max_length // 2)
        for text in texts:
            ids = self.encode(text)
            if not ids:
                out.append(0.0)
                continue
            total_lp = 0.0
            pos = 0
            while pos < len(ids):
                win_start = max(0, pos - (self.max_length - stride))
                win_end = min(len(ids), win_start + self.max_length)
                ctx_ids = [self.eos_id] + ids[win_start:pos] if win_start == 0 and pos == 0 else ids[win_start:pos]
                cont_ids = ids[pos:win_end]
                if not ctx_ids:
                    ctx_ids = [self.eos_id]
                # Score directly
                inp = (ctx_ids + cont_ids)[:-1][-self.max_length :]
                x = torch.tensor([inp], dtype=torch.long, device=self.device)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    roll_kw = dict(self.inference)
                    if supports_kwarg(self.model.forward_hidden, "prompt_end") and "prompt_end" not in roll_kw:
                        roll_kw["prompt_end"] = len(inp) - len(cont_ids)
                    hidden, _ = final_hidden(self.model, x, **roll_kw)
                    logits = F.linear(hidden[0, len(inp) - len(cont_ids) :], self.model.tok_emb.weight).float()
                target = torch.tensor(cont_ids, dtype=torch.long, device=self.device)
                total_lp += float(F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).sum().item())
                pos = win_end
            out.append(total_lp)
        return out

    @torch.inference_mode()
    def generate(self, requests: list[tuple[str, dict[str, Any]]]) -> list[str]:
        """Greedy generation for `generate_until` tasks."""
        out: list[str] = []
        amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        with torch.autocast(self.device.type, dtype=amp_dtype, enabled=self.use_bf16):
            for ctx, gen_kwargs in requests:
                until = gen_kwargs.get("until") or []
                if isinstance(until, str):
                    until = [until]
                cap = int(gen_kwargs.get("max_gen_toks", 256))
                ids = self.encode(ctx)
                if not ids:
                    ids = [self.eos_id]
                max_ctx = max(1, self.max_length - cap)
                if len(ids) > max_ctx:
                    ids = ids[-max_ctx:]
                pred = decode_batch(
                    self.model,
                    self.tok,
                    ids,
                    "lm_eval",
                    self.device,
                    n_samples=1,
                    cap=cap,
                    stops=list(until),
                    inference=self.inference,
                    temperature=0.0,
                )[0]
                out.append(pred["completion"])
        return out


def build_lm_eval_wrapper(engine: HulaLoglikelihoodEngine) -> Any:
    """Wrap a `HulaLoglikelihoodEngine` in an `lm_eval.api.model.LM` instance."""
    try:
        from lm_eval.api.model import LM
    except ImportError as exc:
        raise RuntimeError(
            "`lm-eval` is not installed in this environment. Run with:\n"
            "  uv run --with lm-eval hula-bench lm-eval ..."
        ) from exc

    class HulaLM(LM):
        def __init__(self, eng: HulaLoglikelihoodEngine) -> None:
            super().__init__()
            self._engine = eng

        @property
        def eot_token_id(self) -> int:
            return self._engine.eos_id

        @property
        def max_length(self) -> int:
            return self._engine.max_length

        @property
        def max_gen_toks(self) -> int:
            return 256

        @property
        def batch_size(self) -> int:
            return self._engine.batch_size

        @property
        def device(self) -> str:
            return str(self._engine.device)

        def tok_encode(self, string: str, **_kwargs: Any) -> list[int]:
            return self._engine.encode(string)

        def tok_decode(self, tokens: list[int], **_kwargs: Any) -> str:
            return self._engine.decode_ids(tokens)

        def loglikelihood(self, requests: list[Any]) -> list[tuple[float, bool]]:
            pairs = [(req.args[0], req.args[1]) for req in requests]
            return self._engine.score_loglikelihoods(pairs)

        def loglikelihood_rolling(self, requests: list[Any]) -> list[float]:
            texts = [req.args[0] for req in requests]
            return self._engine.score_rolling(texts)

        def generate_until(self, requests: list[Any]) -> list[str]:
            reqs = [(req.args[0], dict(req.args[1] or {})) for req in requests]
            return self._engine.generate(reqs)

    return HulaLM(engine)


def run_lm_eval(
    *,
    ckpt: Path,
    tokenizer: Path,
    tasks: list[str] | None = None,
    num_fewshot: int = 0,
    batch_size: int = 32,
    depth: int | None = None,
    kernels: str = "custom",
    device_str: str | None = None,
    limit: int | None = None,
    output_dir: Path | None = None,
    seed: int = 0,
) -> Path:
    """Run `lm_eval.simple_evaluate` on a native Hula checkpoint and save standardized summary JSON."""
    try:
        from lm_eval import simple_evaluate
    except ImportError as exc:
        raise RuntimeError(
            "`lm-eval` is not installed. Run with:\n"
            "  uv run --with lm-eval hula-bench lm-eval ..."
        ) from exc

    task_list = list(tasks or DEFAULT_SI1_TASKS)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(tokenizer))
    model, state = load_model_from_ckpt(ckpt, device, kernel_backend=kernels if device.type == "cuda" else "torch")
    engine = HulaLoglikelihoodEngine(model, tok, device, depth=depth, batch_size=batch_size)
    lm = build_lm_eval_wrapper(engine)

    raw_res = simple_evaluate(
        model=lm,
        tasks=task_list,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        limit=limit,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        log_samples=False,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)

    cleaned_results: dict[str, dict[str, Any]] = {}
    for tname, metrics in (raw_res.get("results") or {}).items():
        row: dict[str, Any] = {}
        for k, v in metrics.items():
            if not isinstance(v, (int, float)):
                continue
            clean_k = k.split(",")[0]
            row[clean_k] = float(v)
        cleaned_results[tname] = row

    param_count = sum(p.numel() for p in model.parameters())
    step = int(state.get("step", 0))
    arch = getattr(model, "ARCH", "loop30")

    summary = {
        "benchmark": "lm_eval_si1",
        "arch": arch,
        "model_mode": getattr(model.cfg, "mode", "default"),
        "ckpt": str(ckpt),
        "checkpoint_hash": digest(ckpt),
        "tokenizer": str(tokenizer),
        "tokenizer_hash": digest(tokenizer),
        "step": step,
        "parameters": param_count,
        "context_length": engine.max_length,
        "depth": depth,
        "inference": engine.inference,
        "kernels": kernels,
        "num_fewshot": num_fewshot,
        "seed": seed,
        "limit": limit,
        "elapsed_s": elapsed_s,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "tasks": task_list,
        "results": cleaned_results,
    }

    out_root = output_dir or (ckpt.parent / "eval" / str(step) / "lm_eval_si1" / str(time.time_ns()))
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"=== lm-eval ({arch} step={step}, depth={depth}, {elapsed_s:.1f}s) ===")
    for tname, m in cleaned_results.items():
        acc = f"acc={m['acc']*100:.2f}%" if "acc" in m else ""
        an = f"acc_norm={m['acc_norm']*100:.2f}%" if "acc_norm" in m else ""
        print(f"  {tname:16s} {acc:14s} {an}")
    print(summary_path)
    return summary_path
