# Project Hula — General PyTorch Post-Training Plan

**Current implementation priority** — Follow the [Shrew16 SFT and evaluation plan](SHREW16_SFT_EVAL_PLAN.md) for the v9 pilot. It covers the three-value Shrew16 hidden-state API, the 2,048-token evaluation suite and tests required before training. The stage commands below describe proposed interfaces.

A unified, **model-agnostic, pure-PyTorch** post-training stack under `shared/posttrain/` covering **Mid-Training (CPT), Completion-Only SFT, Verifier Rejection Sampling (RFT/STaR), On-Policy RL (RLOO), and Offline DPO**.

Designed so **Loop30**, **ProbeLoop-50M**, and the next **3–5 experimental architectures** all share the exact same trainers, renderers, verifiers, checkpoints, Quick/Mid regression gates, and live dashboard — with zero HuggingFace/TRL wrapper glue.

This plan unifies the task specs in [LUA_SFT_PLAN.md](LUA_SFT_PLAN.md), [ASSISTANT_SFT_PLAN.md](ASSISTANT_SFT_PLAN.md), and [RL_PLAN.md](RL_PLAN.md), plus the packaged `lua_corpus/` (`popos:~/Projects/trainingdata/lua_corpus/`).

---

## 1. Design Principles

1. **Native PyTorch, zero external RL/SFT frameworks:** All Hula models are compact (`20M–100M` params) native `nn.Module`s with custom recurrence/gating/caching/CUDA kernels. Native PyTorch gives exact control over masked loss normalization, KV-cached rollouts, Loop30 scalar gate LRs, ProbeLoop50 strict-FP32 cores, and `shared/dashboard.py` telemetry.
2. **Full-parameter fine-tuning (no LoRA):** On a 16 GB RTX 5070 Ti (`popos`), a 30M–50M model + AdamW states + BF16 activations + a frozen reference copy for KL/DPO fits in **`< 3 GB` VRAM**. Full FT updates recurrent gates/controllers cleanly and avoids LoRA underfitting at small scale.
3. **One model contract for 2–5+ architectures:** Every model plugs into all post-training stages automatically through [`models/__init__.py::load_model_from_ckpt`](models/__init__.py) and a minimal protocol.
4. **Every stage preserves pretraining checkpoints & Quick/Mid compatibility:** Post-trained checkpoints use `shared/optim.py::save_checkpoint` with lineage metadata (`parent_ckpt`, `parent_sha256`, `posttrain_stage`, `dataset_hashes`), so [`shared/evaluation/runner.py`](shared/evaluation/runner.py) (`Quick` and `Mid`) evaluates them with zero changes.
5. **Measure before scaling:** Every stage has a fast sanity/probe gate on `popos` (`< 2 min`) and a strict prose/code drift guardrail (`≤ +0.05 nats/token` on frozen `Quick`).

---

## 2. Model-Agnostic Interface (`PostTrainContract`)

Any architecture registered in `models/__init__.py` (`loop30`, `probeloop50`, and future models) works with all post-training stages as long as it implements these 6 attributes/methods (which `Loop30Transformer` and `ProbeLoop50Transformer` **already** satisfy):

| Required Member | Purpose |
|---|---|
| `ARCH: str` | Tags checkpoints and dashboard groups (`runs/<arch>/<run_name>/`) |
| `cfg` (`vocab_size`, `max_seq_len`, `mode`, `to_dict()`) | Sequence limits, vocab checks, checkpoint serialization |
| `tok_emb.weight` (or `lm_head_weight() -> Tensor`) | Tied output projection used by masked chunked CE & differentiable sequence log-probs |
| `make_cache(batch_size, max_seq_len, dtype, device)` | Fast KV-cached rollout sampling for RFT/RLOO and greedy dev eval |
| `forward_hidden(input_ids, cache=None, collect_diagnostics=False, **kwargs) -> (hidden, diag)` | Differentiable hidden states for masked SFT, RLOO log-prob rescoring, and DPO |
| `forward(input_ids, targets=None, cache=None, **kwargs) -> (logits, loss, diag)` | Pretraining/CPT forward + cached decoding |

### Optional Model Hooks (Clean Per-Architecture Customization)
Instead of `if arch == ...` scattered across trainers, models may optionally expose two tiny hooks (with sensible defaults in `shared/posttrain/contracts.py`):
- **`posttrain_param_groups(lr: float, weight_decay: float, gate_lr_mult: float = 1.0) -> list[dict]`**
  - Default: 2D+ weights get `weight_decay`, 1D norms/biases/embeddings get `0.0`.
  - Loop30 override: keeps `weight_decay=0.0` on `core_gates` and allows optional `gate_lr_mult` experiments.
  - ProbeLoop50 override: keeps `probe`/`update` controllers cleanly grouped and respects `strict_fp32_core`.
- **`posttrain_eval_ablations() -> dict[str, dict]`**
  - Loop30: `{"normal": {}, "disable_p2": {"gate_override": {"mode": "disable_p2"}}}` — automatically measures whether SFT or RLOO increased Pass-2 reliance!
  - ProbeLoop50: `{"r1": {"n_rounds": 1}, "r3": {"n_rounds": 3}}` — measures whether post-training amplifies multi-round probe refinement!

---

## 3. Code Layout (`shared/posttrain/`)

```text
shared/posttrain/
├── __init__.py
├── contracts.py      # Model protocol, masked_cross_entropy, sequence_logprobs, kl_to_ref, param groups
├── format.py         # Canonical User/Assistant renderer + raw-prompt mode + exact target masking
├── datasets.py       # JSONL SFT dataset, weighted multi-dataset mixer, replay mixer, uint16 CPT loader
├── sampling.py       # Batched KV-cached sampler (greedy / temp / top-p) returning exact token IDs & logprobs
├── verifiers/
│   ├── __init__.py   # Verifier registry (`arithmetic`, `lua_wasm`, `python_docker`, `json_schema`)
│   ├── arithmetic.py # Exact canonical decimal + EOS verifier (RL_PLAN.md)
│   ├── lua_wasm.py   # Sub-second Lua 5.4 sandbox wrapping data/lua_sft/lua.wasm + scripts/lua_worker.mjs
│   ├── python_docker.py # Disposable Docker verifier reusing shared/evaluation/sandbox.py
│   └── json_schema.py   # Raw JSON + key/type/order verifier (ASSISTANT_SFT_PLAN.md)
├── cpt.py            # Stage 0: Domain-adaptive mid-training (e.g. lua_corpus + pretraining replay)
├── sft.py            # Stage 1: Full-param completion-only SFT (+ optional replay + dev eval)
├── rft.py            # Stage 2: Verifier-guided Rejection Sampling / Expert Iteration (STaR)
├── rloo.py           # Stage 3: Probe + on-policy REINFORCE Leave-One-Out (+ optional KL anchor)
├── dpo.py            # Stage 4: Offline DPO / SimPO for non-verifiable preference pairs (1k+ phase)
└── cli.py            # Single entry point: `uv run python -m shared.posttrain <subcommand>`
```

### Critical Shared Math Primitives (`contracts.py`)
1. **`masked_cross_entropy(hidden, lm_head_weight, targets, ignore_index=-100, chunk_tokens=4096)`**
   - Currently [`shared/kernels/torch_ops.py::cross_entropy_torch`](shared/kernels/torch_ops.py#L40-L59) divides by `float(n_toks)` (all positions).
   - For completion-only SFT, `masked_cross_entropy` sums FP32 cross-entropy over chunks with `ignore_index=-100` and divides by **`(targets != ignore_index).sum().clamp(min=1)`** so right-padding and prompt length **never** bias the gradient scale.
   - Tested for exact equality (`< 1e-6` in FP32) against unchunked `F.cross_entropy(..., ignore_index=-100)` and exact invariance to padding length.
2. **`sequence_logprobs(model, input_ids, completion_mask, temperature=1.0, forward_kwargs=None)`**
   - Calls `model.forward_hidden(input_ids, cache=None, **forward_kwargs)` (no KV cache, full differentiable path), projects via `lm_head_weight`, computes FP32 `log_softmax(logits / temperature, dim=-1)`, gathers next-token log-probs at shifted positions `t -> t+1`, and sums over `completion_mask` (completion tokens through `<|eos|>` or cap; excludes prompt, padding, and post-EOS tokens).
   - Verified to match KV-cached rollout log-probs within `< 1e-5` (FP32) / `< 1e-2` (BF16) on every architecture!
3. **`token_kl_to_ref(policy_logprobs, ref_logprobs, mask)`**
   - Optional lightweight KL regularizer (`k3` unbiased estimator `(r - 1) - log(r)` or `log π - log π_ref`) using a frozen FP16/BF16 reference copy of the starting checkpoint (`~60 MB` VRAM for 30M, `~100 MB` for 50M).

---

## 4. The 5-Stage Post-Training Pipeline

### Stage 0 — Domain-Adaptive Mid-Training (`cpt`)
**When to use:** Whenever a pretrained checkpoint lacks raw fluency in a target domain before SFT (e.g., Loop30 saw ~0% Lua during Stage 1/2, so teaching Lua 5.4 from 9K SFT tokens alone is uphill).

- **Inputs:** New `.jsonl.zst` corpus (such as `popos:~/Projects/trainingdata/lua_corpus/code_corpus/lua_oss_000.jsonl.zst` + `docs_corpus/lua_docs_000.jsonl.zst`, pre-tokenized once into `uint16` shards via `crates/hula-pack`) mixed with pretraining replay from `loop30_shards/`.
- **Default recipe (Lua CPT):**
  - Token budget: `25M–50M` tokens (~200–400 optimizer steps at `131,072` tok/step → **~3–6 min** on `popos`).
  - Domain mix: **`40%` Lua (`lua_oss` + `lua_docs`) / `40%` prose+code replay / `20%` synth replay**.
  - Schedule: Fresh AdamW, cosine LR `5e-5 → 1e-5` (10% warmup), `wd=0.1` (`0.0` on gates/norms).
- **Gate:** Lua held-out NLL drops sharply while `Quick` prose/code loss stays within `+0.03 nats/token`.

```bash
uv run python -m shared.posttrain cpt \
  --ckpt runs/stage2a_v02_warm_unshared_400M/ckpt_final.pt \
  --target-shards ~/Projects/trainingdata/lua_corpus_shards \
  --replay-shards ~/Projects/trainingdata/loop30_shards \
  --target-ratio 0.40 --tokens 30000000 --lr 5e-5 \
  --run-name runs/loop30/cpt_lua_30M
```

---

### Stage 1 — Completion-Only Supervised Fine-Tuning (`sft`)
Implements [LUA_SFT_PLAN.md](LUA_SFT_PLAN.md#L109) and [ASSISTANT_SFT_PLAN.md](ASSISTANT_SFT_PLAN.md#L59-L77) identically across every Hula architecture.

- **Canonical Conversation Rendering (`format.py`):**
  ```text
  User
  <turn 1 user>
  Assistant
  <turn 1 assistant>
  User
  <final user request>
  Assistant
  <final assistant target><|eos|>
  ```
  - **Supervision mask:** Only tokens of `<final assistant target>` plus one `<|eos|>` are supervised; all role lines, prior turns, user text, and right-padding are masked to `-100`.
  - **Overlength handling:** Never silently truncate training targets; fail/warn on any row exceeding `--max-seq-len` (default `1024` for pilots, up to `4096` for later milestones).
- **Multi-Dataset Mixing & Pretraining Replay:**
  - Supports arbitrary weighted mixtures by **supervised target token share** (directly supporting `ASSISTANT_SFT_PLAN.md`'s `100/0`, `70/30`, and `50/50` Lua/Assistant experiments — logging the exact realized token ratio per category!).
  - Optional `--replay-shards` (`--replay-ratio 0.05–0.10`) injects 1 replay sequence per batch to anchor general prose/code fluency.
- **Hyperparameters (30M–50M defaults):**
  - Full-parameter AdamW (`betas=(0.9, 0.95)`, `eps=1e-8`, `grad_clip=1.0`), `wd=0.01` (`0.0` on gates/norms/embeddings).
  - LR: `1e-5` to `3e-5`, linear warmup `5%`, cosine decay to `10%`.
  - Batch size: `16–32` conversations (via gradient accumulation), `2–4` epochs at `100` rows (mechanics sanity check) and `1–3` epochs at `1,000–20,000` rows.
  - Logging: Emits standard `metrics.jsonl` (`sft_loss`, `supervised_tokens`, `grad_norm`, plus Loop30 16-gate telemetry / ProbeLoop50 probe stats) so the live dashboard tracks SFT runs automatically.

```bash
# Example: 70/30 Lua + Assistant SFT on any model checkpoint
uv run python -m shared.posttrain sft \
  --ckpt runs/loop30/cpt_lua_30M/ckpt_final.pt \
  --datasets data/lua_sft/reviewed_v1/train.jsonl:0.7 data/assistant_sft/reviewed_v1/train.jsonl:0.3 \
  --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
  --epochs 3 --batch-size 16 --lr 2e-5 \
  --run-name runs/loop30/sft_lua70_asst30_v1
```

---

### Stage 2 — Verifier-Guided Rejection Sampling / Expert Iteration (`rft`)
**Why include RFT (STaR) between SFT and RLOO:** For 30M–50M models on code tasks (especially Lua), online RL stalls if pass@1 is near 0% and can be noisy on long rollouts. Offline rejection sampling is **100% on-policy, completely stable**, and turns your fast deterministic verifiers (`lua.wasm`, arithmetic, Python Docker, JSON schema) into an automatic self-improvement loop.

- **Loop (1–3 rounds):**
  1. Generate `K = 8` (or `16`) completions per training prompt at `T = 0.8–1.0` using batched KV-cached `sampling.py`.
  2. Grade every completion with the task's verifier (`lua_wasm`, `arithmetic`, `python_docker`, or `json_schema`) checking **both** semantic correctness and requested output format.
  3. Deduplicate passing completions per prompt (keep up to `max_per_prompt = 2`, optionally preferring shortest clean solution) → write `rft_round<N>_train.jsonl` + pass@1 / pass@K audit report.
  4. Fine-tune from the **base/CPT checkpoint** (standard STaR — avoids compounding overfitting across rounds!) on `gold_sft + verified_rft` using `sft.py`.
- **Bonus:** Rejected samples paired with accepted samples on the same prompt are automatically archived as ready-made `(chosen, rejected)` pairs for Stage 4 DPO!

```bash
uv run python -m shared.posttrain rft \
  --ckpt runs/loop30/sft_lua70_asst30_v1/ckpt_final.pt \
  --base-ckpt runs/loop30/cpt_lua_30M/ckpt_final.pt \
  --prompts data/lua_sft/reviewed_v1/train.jsonl \
  --checks data/lua_sft/reviewed_v1/checks.jsonl \
  --verifier lua_wasm --samples-per-prompt 8 --temperature 0.8 \
  --run-name runs/loop30/rft_lua_r1
```

---

### Stage 3 — On-Policy RL with Verifiable Rewards (`probe` + `rloo`)
Directly implements [RL_PLAN.md](RL_PLAN.md) in a model-agnostic way so every architecture can run identical controlled SFT-vs-RLOO comparisons.

- **Step 3A — Mandatory Probe Gate (`probe`):**
  - Samples `1` greedy + `G = 4` stochastic completions (`T = 1.0`) per probe prompt (`64` for arithmetic, `32` for Python/Lua).
  - Reports greedy accuracy, sampled accuracy, histogram of `0/1/2/3/4` successes per prompt, missing-EOS count, peak VRAM, and wall-clock time.
  - Enforces the exact [RL_PLAN.md](RL_PLAN.md#L26-L30) go/no-go rule:
    - `≥ 8 / 64` mixed groups (`1–3` successes): ready for RLOO!
    - `< 8 / 64` mixed groups & mostly all-wrong: run 1 completion-only SFT warm-up pass, save common starting checkpoint, and re-probe once.
    - Still `< 8 / 64` mixed (or saturated): stop and diagnose before spending RL compute.
- **Step 3B — On-Policy RLOO (`rloo`):**
  - **Rollout (no grad, fixed weights):** Group equal-length prompts for `model.make_cache(...)`, sample `G = 4` (or `8`) fresh completions, store exact token IDs, stop positions, and rollout log-probs (never re-tokenize text!).
  - **Leave-one-out advantages:** For group rewards $r_1, \dots, r_G$:
    $$A_i = r_i - \frac{1}{G - 1} \sum_{j \neq i} r_j$$
    Uniform groups yield $A_i = 0$; skip the optimizer step entirely if an entire batch is uniform (prevents AdamW momentum drift).
  - **Differentiable update (1 step per rollout batch, then discard samples):**
    Recompute `logp_i = sequence_logprobs(model, ...)` with gradients enabled and minimize:
    $$\mathcal{L}_{\text{RLOO}} = -\frac{1}{B \cdot G} \sum_{i=1}^{B \cdot G} \operatorname{stopgrad}(A_i)\,\log \pi_\theta(y_i \mid x_i) \;+\; \beta\,\operatorname{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
    - `--kl-beta 0.0` reproduces [RL_PLAN.md](RL_PLAN.md#L49) verbatim (zero reference model overhead).
    - `--kl-beta 0.02` is available for longer multi-epoch or Lua-code RL runs to prevent EOS collapse and protect `Quick` NLL (`~60 MB` VRAM for frozen 30M ref).
  - **Matched SFT control:** `--also-run-sft-control` trains a twin completion-only SFT branch from the exact same frozen starting checkpoint, same prompt order, same optimizer hyperparameters (`lr=1e-5`, `wd=0.0`, `grad_clip=1.0`), and writes a side-by-side paired-bootstrap report!
- **3-Rung Verifiable Curriculum:**
  1. **Rung 1 — Arithmetic (`CALC: a + b =`, 512 train / 128 dev / 170 test / 256 3-digit transfer):** Instant reward, `< 15 min` total for SFT + RLOO combined.
  2. **Rung 2 — One-line Python (`a*x + b`):** Docker sandboxed (`python:3.12-slim`), 32 train / 16 dev / 16 test.
  3. **Rung 3 — Verifiable Lua tasks (`lua_wasm`):** Uses `data/lua_sft/lua.wasm` (~ms per execution, 50× faster than Docker) once CPT+SFT brings mixed-group rates above threshold.

```bash
# 1. Probe any model checkpoint first
uv run python -m shared.posttrain probe \
  --ckpt runs/stage2a_v02_warm_unshared_400M/ckpt_final.pt \
  --task arithmetic --n-prompts 64 --samples 4

# 2. Run matched SFT vs RLOO comparison (works identically on stage2b control or probeloop50!)
uv run python -m shared.posttrain rloo \
  --ckpt runs/stage2a_v02_warm_unshared_400M/ckpt_final.pt \
  --task arithmetic --passes 2 --batch-size 16 --samples 4 --lr 1e-5 --kl-beta 0.0 \
  --also-run-sft-control \
  --run-name runs/loop30/rl_arith_stage2a
```

---

### Stage 4 (1,000+ Rows Phase) — Offline DPO / SimPO (`dpo`)
**When to use:** Once Lua/Assistant datasets reach `1,000+` conversations and you want to sharpen **non-verifiable** behaviors where unit tests don't apply:
- Strict format compliance ("return only the function, no Markdown" vs. fenced output)
- Clarification vs. guessing when inputs are missing
- Concise explanations without contradicting earlier arithmetic/reasoning

- **Sources of `(prompt, chosen, rejected)` pairs:**
  - Accepted vs. rejected drafts already cached by `scripts/generate_lua_sft.py` and `scripts/generate_assistant_sft.py`.
  - Passing vs. failing verifier rollouts archived during Stage 2 `rft`.
- **Implementation (~80 lines in `shared/posttrain/dpo.py`):** Uses `sequence_logprobs` on `policy` and frozen `ref` with standard DPO loss $-\log \sigma\big(\beta [(\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))]\big)$ (length-normalized option for SimPO) + optional `0.1 × SFT(y_w)` NLL anchor (RPO/CPO style) to prevent chosen-probability drop.

---

## 5. Multi-Model Scientific Comparison Protocol (2–5 Models)

Because every architecture uses the exact same `shared/posttrain/` pipeline, comparing Loop30, ProbeLoop-50M, and future models #3–#5 becomes a clean, apples-to-apples matrix:

| Model / Variant | Pretrain Baseline | CPT (Lua) | SFT (Lua + Asst) | RFT (STaR) | RLOO vs SFT (Arith / Py / Lua) | Mechanistic Replay |
|---|---|---|---|---|---|---|
| **Loop30 2-Pass** (`stage2a_v02_warm_unshared_400M`) | Done (`1.4B` tok) | Same recipe | Same splits & seed | Same verifier | Matched prompts + bootstrap CI | `disable_p2` + 16 gates |
| **Loop30 1-Pass Control** (`stage2b_v02_ctrl_591M`) | Done (`1.59B` tok, FLOP-matched) | Same recipe | Same splits & seed | Same verifier | Matched prompts + bootstrap CI | — (1-pass baseline) |
| **ProbeLoop-50M** (`probe` vs `ctrl_recurrence`) | Planned | Same recipe | Same splits & seed | Same verifier | Matched prompts + bootstrap CI | `n_rounds = 1 vs 3` |
| **Future Models #3–#5** | Register in `models/__init__.py` | Zero new code | Zero new code | Zero new code | Zero new code | Optional `posttrain_eval_ablations()` |

### Mandatory Guardrails on Every Post-Training Run
- **Frozen `Quick` check** before and after post-training (`uv run python -m shared.evaluation.runner --suite quick --ckpt ...`): flag any prose or code NLL increase `> 0.05 nats/token`.
- **Split & contamination locks:** Keep all evaluation families (`dev.jsonl`, `test.jsonl`, Quick/Mid, Reasoning Gym, 48 Python tasks, Track A holdout) strictly out of CPT, SFT, RFT, RLOO, and DPO updates.
- **Lineage logging:** Every checkpoint saves `parent_ckpt`, `parent_sha256`, `tokenizer_sha256`, `dataset_sha256s`, `seed`, `posttrain_stage`, and `rollouts_seen`.

---

## 6. Resource & Runtime Budget on `popos` (RTX 5070 Ti 16 GB)

| Stage | Scope | Est. VRAM (30M / 50M) | Est. Wall Time on `popos` |
|---|---|---:|---:|
| **Stage 0: Lua CPT** | `30M` tokens (`B=4, T=4096`) | `~4.5 / 6.5 GB` | **~3.5 – 6 min** |
| **Stage 1: SFT (100-row pilot)** | `3` epochs (`100–200` rows, `T≤1024`) | `~1.5 / 2.5 GB` | **< 15 sec** |
| **Stage 1: SFT (1,000 / 20,000 rows)** | `2` epochs (`T≤1024`) | `~2.0 / 3.0 GB` | **~1 min / ~15 min** |
| **Stage 2: RFT (`K=8` Lua WASM)** | `100` / `1,000` prompts | `~1.5 / 2.5 GB` | **~20 sec / ~3 min** |
| **Stage 3: RLOO + SFT Control (Arith)** | `512` prompts × `2` passes × `G=4` | `~1.8 / 2.8 GB` | **~4 – 12 min** |
| **Stage 4: Offline DPO** | `1,000` pairs × `2` epochs | `~2.0 / 3.2 GB` | **~1 – 2 min** |

---

## 7. Build Order & Verification Tests

Build incrementally — each phase ships working code + unit tests (`tests/test_posttrain.py`) verified on **both** `Loop30Transformer` and `ProbeLoop50Transformer`:

1. **Phase 1 — Core Contracts + SFT (`contracts.py`, `format.py`, `datasets.py`, `sft.py`, `cli.py`):**
   - Implement `masked_cross_entropy`, `sequence_logprobs`, `format.py`, weighted multi-dataset SFT + optional replay.
   - **Tests:**
     - `masked_cross_entropy` matches unchunked FP32 `F.cross_entropy(..., ignore_index=-100)` within `1e-6` and is **strictly invariant** to added right-padding.
     - Exact next-token shift + `<|eos|>` supervision check on single-turn and two-turn conversations (`ASSISTANT_SFT_PLAN.md` GA-M02).
     - Smoke-train 5 steps on both tiny `Loop30Transformer` and tiny `ProbeLoop50Transformer`, save checkpoint, reload via `load_model_from_ckpt`.
   - **First GPU sanity check on `popos`:** Run pilot SFT on `data/lua_sft/reviewed_v1` + `data/assistant_sft/reviewed_v1` (verify loss drops cleanly and model outputs requested format + EOS).

2. **Phase 2 — Batched Sampler + Verifiers + RL Probe + RLOO (`sampling.py`, `verifiers/`, `rloo.py`):**
   - Implement equal-length batched KV-cached sampling, `arithmetic` + `lua_wasm` + `python_docker` + `json_schema` verifiers, `probe`, and `rloo` (with `--also-run-sft-control` and `--kl-beta`).
   - **Tests:**
     - Cached rollout log-probs vs recomputed `sequence_logprobs` agree within `< 1e-5` (FP32) on **both** Loop30 (1-pass & 2-pass) and ProbeLoop50!
     - Exact RLOO advantages: `[1, 0, 0, 0] -> [1.0, -1/3, -1/3, -1/3]`; uniform `[0,0,0,0]` / `[1,1,1,1]` batches perform **zero** parameter updates.
     - Finite nonzero gradients across all 16 Loop30 scalar gates and ProbeLoop50 P/U controllers.
     - Known pass, known fail, and timeout tests for `arithmetic` and `lua_wasm` verifiers.
   - **First GPU experiment on `popos`:** Run `probe` then `rloo --also-run-sft-control` on `runs/stage2a_v02_warm_unshared_400M/ckpt_final.pt` (and then `stage2b_v02_ctrl_591M` if promising!).

3. **Phase 3 — Lua Mid-Training (`cpt.py`) + Verifier Rejection Sampling (`rft.py`):**
   - Pack `popos:~/Projects/trainingdata/lua_corpus/` into `uint16` shards with `crates/hula-pack` (using `loop30_tokenizer`).
   - Run 30M-token Lua CPT from `stage2a_v02_warm_unshared_400M` (5 min on `popos`), followed by Lua+Assistant SFT and `lua_wasm` RFT.

4. **Phase 4 — Offline DPO (`dpo.py`):**
   - Implement once `lua_sft` and `assistant_sft` reach the `1,000`-conversation milestone with archived `(chosen, rejected)` pairs.
