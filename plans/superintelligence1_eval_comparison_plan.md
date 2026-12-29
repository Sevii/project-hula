# Plan: Apples-to-Apples Eval Suite vs. `Superintelligence-1`

## 1. Objective & Scope

Measure how Project Hula's tiny looped models (`Trapdoor-24M`, `Mantis-Turbo`, `Gecko-50M`, `Shrew-16M`, and future successors) stand up against **[CyberTofue/Superintelligence-1](https://github.com/CyberTofue/Superintelligence-1)** (`plasmova/Superintelligence-1`, `v1.1.0`: `72.9M` params, `20B` pretrain tokens + CoT SFT + 2 rounds of verifiable math/science RL, `2048` context) across **math, coding, and problem-solving**—using identical splits, prompts, and grading rules.

**Explicit priorities:**
- **Primary focus:** Math reasoning (`GSM8K`, `MATH-500` with `pass@1` + `maj@k` / `pass@k`), coding (`MBPP-Lua`, `HumanEval-Lua`, `lua_exec`), and multi-step problem solving (`ARC-Challenge`, `ARC-Easy`, `SciQ`, `BBH`, `PrOntoQA`, `Tiny MazeEval`).
- **Secondary parity checks:** `PIQA`, `WinoGrande`, `HellaSwag` (included automatically via the same 0-shot `lm-eval` command for full table completeness).
- **Explicitly deprioritized / out of scope:** `WikiText-103` perplexity (knowledge/language-modeling density is not Hula's goal and isn't directly comparable across 8k/16k vs. Phi-3 32k tokenizers without BPB).

---

## 2. Two-Way Benchmark Matrix

To avoid a one-sided comparison (Superintelligence-1 explicitly trained on AI2 ARC, SciQ, GSM8K, and Hendrycks MATH in SFT/RL, while reporting zero coding or logic-chain evals), we build a **bidirectional scoreboard**:

### Track A — Run Hula Checkpoints on Superintelligence-1's Benchmarks
| Benchmark | Dataset & Split | Metrics (Exact Parity) | Superintelligence-1 (`v1.1.0`) | Implementation Path |
|---|---|---|---:|---|
| **GSM8K** | `openai/gsm8k` (`main`, test, 1,319) | `pass@1` (greedy), `maj@8`, `pass@8` | `18.95%` / `23.58%` maj@8 | Extend existing `shared/evaluation/math_lua` with `maj@k` / `pass@k` sampling + `<think>` stripping |
| **MATH-500** | `HuggingFaceH4/MATH-500` (test, 500) | `pass@1`, `maj@4`, `maj@8`, `pass@8` | `4.00%` / `6.80%` / `7.20%` / `19.00%` | New frozen `data/eval/math500_v1/` bundle + `\boxed{...}` / SymPy math grader |
| **ARC-Challenge** | `ai2_arc` (test, 1,172) | `acc_norm` *(headline)* & `acc` | `27.30%` (`23.12%`) | Native `lm-evaluation-harness` adapter (`num_fewshot=0`) |
| **ARC-Easy** | `ai2_arc` (test, 2,376) | `acc` *(headline)* & `acc_norm` | `47.52%` (`43.52%`) | Native `lm-evaluation-harness` adapter (`num_fewshot=0`) |
| **SciQ** | `sciq` (test, 1,000) | `acc` *(headline)* & `acc_norm` | `79.40%` (`75.90%`) | Native `lm-evaluation-harness` adapter (`num_fewshot=0`) |
| **PIQA** | `piqa` (val, 1,838) | `acc` *(headline)* & `acc_norm` | `58.71%` (`57.73%`) | Native `lm-evaluation-harness` adapter (`num_fewshot=0`) |
| **WinoGrande** | `winogrande_xl` (val, 1,267) | `acc` | `50.91%` | Native `lm-evaluation-harness` adapter (`num_fewshot=0`) |
| **HellaSwag** | `hellaswag` (val, 10,042) | `acc_norm` *(headline)* & `acc` | `31.79%` (`29.30%`) | Native `lm-evaluation-harness` adapter (`num_fewshot=0`, full split vs. 256 in `Mid`) |

### Track B — Run `plasmova/Superintelligence-1` on Hula's Coding & Problem-Solving Benchmarks
Superintelligence-1 does not report coding, BBH, or interactive problem-solving scores. Running their public Hugging Face weights on our frozen suites measures generalization where Hula is built to shine:

| Hula Suite | Items | What It Tests | Superintelligence-1 Run Mode |
|---|---:|---|---|
| **MBPP-Lua** (`math_lua_v1`) | 397 | Executable Lua function writing (`pass@1`, WASM Lua 5.4) | `effort: none` (direct) + `effort: medium` (CoT) |
| **HumanEval-Lua** (`math_lua_v1`) | 161 | Executable Lua coding transfer (`pass@1`) | `effort: none` + `effort: medium` |
| **BBH (3 tasks)** (`math_lua_v1`) | 750 | Symbolic/logical reasoning (`boolean_expressions`, `tracking_shuffled_objects_three_objects`, `web_of_lies`) | `effort: none` + `effort: medium` |
| **PrOntoQA 4/5-hop pairs** | 200 pairs | Multi-hop deduction robustness (complete-pair exact match) | `effort: none` (zero-CoT apples-to-apples with Hula looping) + `effort: medium` |
| **Tiny MazeEval** | 20 mazes | Interactive multi-step navigation & error recovery | `effort: none` + `effort: low` |

---

## 3. Architecture & Design

### Component 1 — Native Hula `lm-evaluation-harness` Adapter (`shared/evaluation/lm_eval_adapter.py`)
Instead of re-implementing prompt templates and length normalization for 6 datasets by hand, wrap any native Hula checkpoint in a thin `lm_eval.api.model.LM` subclass (`HulaLM`):

- **Loads any Hula architecture** via `models.load_model_from_ckpt(ckpt, device, kernel_backend="custom")` (supports `mantis_turbo`, `trapdoor24`, `gecko50`, `shrew16`, `probeloop50`, `loop30`).
- **Explicit depth control (`--depth`):** Maps cleanly to each model's recurrence parameter (`cycles` for `mantis_turbo`, `r_burrow` for `trapdoor24`, `n_passes` for `gecko50`/`shrew16`), defaulting to `shared.model_api.evaluation_kwargs(model)`. This lets us measure whether extra test-time loops lift `ARC-Challenge`, `SciQ`, `PIQA`, `WinoGrande`, and `HellaSwag` with zero extra parameters.
- **Implements `loglikelihood(requests)`** (batched right-padded BF16 forward passes over `shared.model_api.final_hidden` + `model.lm_head`, respecting `max_seq_len` truncation from the left, exact token-boundary continuation log-probs + `is_greedy`).
- **Implements `loglikelihood_rolling(requests)`** and **`generate_until(requests)`** (using Hula's native KV-cached decode).
- **Zero core dependency bloat:** Keep `lm-eval` out of `[project.dependencies]` in `pyproject.toml`; invoke cleanly via a wrapper CLI `scripts/eval_lm_harness.py` under `uv run --with lm-eval ...` (or an optional `[dependency-groups] eval` group), saving standardized JSON into `runs/<arch>/<run>/eval/<step>/lm_eval_si1/<timestamp>/summary.json`.

**Target CLI:**
```bash
uv run --with lm-eval python scripts/eval_lm_harness.py \
  --ckpt runs/mantis_turbo/mantis_turbo_1B_v2/ckpt_final.pt \
  --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
  --tasks arc_easy,arc_challenge,hellaswag,piqa,winogrande,sciq \
  --kernels custom --depth 12 --batch-size 32
```

---

### Component 2 — `MATH-500` Frozen Bundle + Grader (`shared/evaluation/math500/`)
Keep `data/eval/math_lua_v1/` completely untouched (preserving its manifest SHA-256) and add a focused `math500_v1` module + bundle:

1. **One-time frozen export (`scripts/prepare_math500.py`):**
   - Exports all 500 items from `HuggingFaceH4/MATH-500` (`test` split, pinned revision) into `data/eval/math500_v1/` with `prompts.jsonl`, `keys.jsonl`, and `manifest.json` (SHA-256 verified, split into `pilot` = 100 stratified by level 1–5 + `confirm` = 400 + `full` = 500).
   - Supports both plain math prompt and Hula chat/CoT format (`--chat`).
2. **Answer extraction & equivalence grading (`shared/evaluation/math500/grading.py`):**
   - Strips optional `<think>...</think>` blocks before final-answer extraction (with fallback inside/after block if unclosed).
   - Extracts last `\boxed{...}` (with balanced brace parsing for nested LaTeX like `\frac{\sqrt{3}}{2}`), falling back to `#### <ans>` / `the answer is <ans>`.
   - Equivalence ladder:
     1. Exact normalized string match (whitespace, `\left`/`\right`, `$`, trailing period stripped).
     2. Canonical decimal/fraction equality (`Decimal` / `Fraction`).
     3. Optional symbolic equivalence via `sympy` (`simplify(a - b) == 0`) with a strict per-item timeout so adversarial LaTeX never hangs grading.
   - Reports overall accuracy plus breakdown by MATH difficulty Level `1–5` and subject (`Algebra`, `Number Theory`, `Counting & Probability`, `Geometry`, `Intermediate Algebra`, `Prealgebra`, `Precalculus`).

---

### Component 3 — Test-Time Sampling (`maj@k` / `pass@k`) + Depth Sweep in Math Evals
Extend `shared/evaluation/math_lua/` (and share the sampling helper with `math500/`) to support multi-sample reasoning evaluation:

- **New flags:**
  - `--samples K` (default `1` = deterministic greedy, preserving 100% backward compatibility with existing repeat-verification). When `K > 1` (e.g., `K = 8`), run 1 greedy pass (`pass@1`) + `K` temperature-sampled rollouts (`--temperature 0.6 --top-p 0.95 --seed 1729`) using batched KV-cached generation (`B = K` for the same prompt!).
  - `--depth D` + `--kernels custom` (generalizing `--passes` beyond Gecko50 so `Trapdoor-24M` and `Mantis-Turbo` run at full Blackwell custom-kernel speed and can sweep `C ∈ {6, 9, 12}`).
  - `--strip-think` (for CoT / SFT / RL checkpoints that emit `<think>...</think>` reasoning before the final answer).
- **Metrics reported per benchmark (`GSM8K` and `MATH-500`):**
  - `pass@1` (greedy, deterministic)
  - `maj@4` (majority vote over first 4 normalized valid parsed answers; ties broken deterministically by first occurrence)
  - `maj@8` (majority vote over all 8 samples)
  - `pass@8` (at least 1 of 8 samples correct — measures latent reasoning ceiling!)
  - `valid_rate` (fraction of samples yielding a parseable final answer) and `avg_gen_tokens` (tracks token efficiency vs. Superintelligence-1's CoT length).

> **Key Hula Research Question Unlocked:** On RTX 5070 Ti, we can directly plot **Test-Time Loop Depth** (`C=6 → 9 → 12` at `n=1`) vs. **Test-Time Sampling** (`n=1 → 4 → 8` at `C=6`) at matched total FLOPs and wall-clock latency!

---

### Component 4 — Hugging Face Runner for `plasmova/Superintelligence-1` on Hula Evals
To evaluate `Superintelligence-1` on Track B (`MBPP-Lua`, `HumanEval-Lua`, `BBH`, `PrOntoQA`, `Tiny MazeEval`) without polluting Hula's core runtime:

- Add `scripts/eval_hf_on_hula.py` (run with `uv run --with transformers --with accelerate --with safetensors`):
  - Loads `plasmova/Superintelligence-1` (`trust_remote_code=True`, `dtype=bfloat16`).
  - Supports `--effort none|low|medium|high` (injecting their documented `Reasoning effort: <level>` system prompt and stripping `<think>...</think>` before passing completions to Hula's exact frozen graders!).
  - Outputs standard `items.jsonl` + `summary.json` using the **exact same** `shared/evaluation/math_lua/grading.py`, `lua.py` (Lua 5.4 WASM sandbox), `eval_prontoqa_pairs`, and `maze_loop_fuel` graders.
  - Also runs a quick sanity check on 50 GSM8K items to confirm our HF chat/effort invocation reproduces their reported ~19% `pass@1` range before trusting Track B scores!

---

### Component 5 — Unified Comparison Report & `hula-q` Integration
1. **Reference snapshot (`data/eval/baselines/superintelligence_1_v1.1.0.json`):**
   - Commit the exact `v1.1.0_results.json` numbers (with source URL & date) alongside context metadata (`params=72.9M`, `pretrain_tokens=20B`, `posttrain=CoT SFT + 2x RL`).
2. **Comparison report generator (`scripts/compare_superintelligence1.py`):**
   - Reads any Hula eval directories (`lm_eval_si1`, `math_lua_v1`, `math500_v1`, `prontoqa`, `maze`) + `Superintelligence-1` Track A & Track B JSONs.
   - Emits a clean Markdown + JSON comparison table including:
     - **Raw scores** side-by-side (both `acc` and `acc_norm` where applicable).
     - **Context header row** showing `Params`, `Pretrain Tokens`, `Training Stage` (`Base` vs `SFT` vs `RL`), and `Eval Depth / Samples` so base 1B-token Hula runs are never conflated with 20B-token RL models.
     - **Efficiency columns:** Score per `10M` params and per `1B` pretrain tokens (plus RTX 5070 Ti `tok/s`).
3. **Overnight queue template (`queues/examples/eval_vs_si1.yaml`):**
   - Ready-to-run `hula-q submit` manifest that queues Track A (`lm-eval` 6 tasks + `GSM8K` `pass@1`/`maj@8` + `MATH-500` `pass@1`/`maj@8` + `MBPP-Lua`/`HumanEval-Lua`/`BBH`) on `popos` overnight in one command.

---

## 4. Phased Implementation Plan

### Phase 1 — `lm-evaluation-harness` Adapter (Immediate Parity on 6 Benchmarks)
- Implement `shared/evaluation/lm_eval_adapter.py` (`HulaLM`) + `scripts/eval_lm_harness.py`.
- Add unit tests in `tests/test_lm_eval_adapter.py` (testing `loglikelihood` exact token scoring, left-truncation, batching, and depth kwargs against a tiny synthetic model without needing network or `lm-eval` datasets).
- **Smoke verify on `popos` via `hula-q`:** Run `--limit 50` on `trapdoor24` or `mantis_turbo` (~15 sec), then full 6-task run (~4–8 min on RTX 5070 Ti).

### Phase 2 — `MATH-500` Bundle + Batched `maj@k` / `pass@k` Sampling
- Build `scripts/prepare_math500.py` and freeze `data/eval/math500_v1/` (500 items, pilot/confirm/full).
- Implement `shared/evaluation/math500/` (balanced `\boxed{}` extractor, canonical/SymPy equivalence grader, level/subject breakdown).
- Extend `shared/evaluation/math_lua/generate.py` & `runner.py` with `--samples K`, `--depth`, `--kernels`, `--strip-think`, and `maj@4` / `maj@8` / `pass@8` aggregation.
- Add unit tests in `tests/test_math500_and_voting.py` (LaTeX/boxed extraction edge cases, majority voting tie-breaking, `pass@k` math).

### Phase 3 — Track B (`plasmova/Superintelligence-1` on Hula Coding & Problem-Solving)
- Commit `data/eval/baselines/superintelligence_1_v1.1.0.json`.
- Implement `scripts/eval_hf_on_hula.py` for running `plasmova/Superintelligence-1` on `MBPP-Lua`, `HumanEval-Lua`, `BBH`, `PrOntoQA` pairs, and `Tiny MazeEval` (at `effort: none` and `effort: medium`), with a 50-item GSM8K sanity check.
- Queue the one-time `Superintelligence-1` Track B evaluation on `popos` via `hula-q` and cache its summary JSON under `data/eval/baselines/` so future Hula checkpoints compare against it without re-running Superintelligence-1!

### Phase 4 — Unified Scoreboard & Queue Manifest
- Implement `scripts/compare_superintelligence1.py` (Markdown + JSON report + optional poster-ready summary).
- Add `queues/examples/eval_vs_si1.yaml` and document usage in `docs/guides/evaluation.md`.
- Run a full end-to-end comparison on your best current checkpoint (e.g., `Trapdoor-24M` / `Mantis-Turbo`) vs. `Superintelligence-1`.

---

## 5. Runtime Estimates on `popos` (RTX 5070 Ti)

| Job | Est. GPU Time (25M–73M model, BF16) | Notes |
|---|---:|---|
| 6× `lm-eval` tasks (full splits, 0-shot) | ~4–8 min | Pure prefill/loglikelihood, high batch size (`32–64`) |
| `GSM8K` full (1,319, greedy `pass@1`) | ~4–8 min | Depends on CoT vs. direct answer length |
| `GSM8K` full (`maj@8`, batched `B=8`) | ~15–25 min | Batched 8-sample decode per prompt |
| `MATH-500` full (`pass@1` + `maj@8`, `B=8`) | ~8–15 min | 500 items, up to 512–1024 gen tokens |
| `Superintelligence-1` Track B (one-time baseline) | ~15–25 min | Run once on `popos`, reuse cached baseline JSON forever |

Total full comparison per Hula checkpoint: **~35–55 minutes** on `popos` (fits easily in an overnight `hula-q` batch right after training!).
