# Loop30 Training Plan — Project Hula

> **Target Spec:** [docs/loop30_text.md](docs/loop30_text.md) ([PDF](docs/loop30_glm_inspired_spec.pdf))
> **Hardware:** `popos` desktop — RTX 5070 Ti (16 GB VRAM, Blackwell `sm_120`, CUDA 13.2), Ryzen 9 9950X (16C/32T), 64 GB RAM, dual 2 TB NVMe SSDs (~488 GB free)
> **Goal:** Train, convert, and scientifically benchmark **Loop30** (29.4M params, 8 distinct / 12 executed blocks, fixed 2-pass gated core with hybrid global+local KV) against a **FLOP-matched continued 1-pass baseline**, fitting cleanly inside Project Hula's **1–2 hour** desktop training budget.

---

## 1. Executive Summary & Feasibility Check

Loop30 is a great fit for the `popos` RTX 5070 Ti. All parameter counts, KV budgets, VRAM footprints, and training times check out cleanly:

| Budget Item | Loop30 Value | Notes |
| --- | --- | --- |
| **Distinct parameters** | **29,377,040** (`29,368,832` in Stage 1 base) | Exact match: `4,194,304` tied emb + `25,174,016` (8 blocks) + `512` final norm + `8,208` (16 gates) |
| **Persistent KV cache** (`T=4096`, `B=1`, BF16) | **33.0 MiB** | `32.0 MiB` global (8 layers × 4,096) + `1.0 MiB` pass-2 local (4 core layers × 256) |
| **Training peak VRAM** (`T=4096`, `B_micro=4`–`8`, BF16) | **~6–10 GiB** (of 15.5 GiB usable) | No activation checkpointing needed (provided Pass-2 uses fused attention, not materialized `[T, 2T]` scores) |
| **Stage 1 (1B tokens, 1-pass base)** | **~66–103 min** (`276.9` PFLOPs) | One-time **reusable foundation checkpoint** (`7,630` steps @ batch `131,072`) |
| **Stage 2A (200M tokens, 2-pass conversion)** | **~19–30 min** (`81.8` PFLOPs) | `1,526` steps from Stage 1 foundation |
| **Stage 2B (FLOP-matched 1-pass control)** | **~19–30 min** (`81.8` PFLOPs) | **`295.4M` tokens** (`2,254` steps) at exact `T=4096` FLOP match |

### Realistic Runtime Budget (RTX 5070 Ti)

Excluding compile, eval, and checkpointing overhead, finishing all three runs (`440.5` PFLOPs total) in under 2 hours requires **~61.2 sustained TFLOP/s**:

| Sustained Throughput | Stage 1 (1B base) | Stage 2A (200M 2-pass) | Stage 2B (295M 1-pass) | First Full Cycle | Subsequent Conversion + Control |
| --- | ---: | ---: | ---: | ---: | ---: |
| **45 TFLOP/s** *(conservative)* | 103 min | 30 min | 30 min | **163 min** | **60 min** |
| **55 TFLOP/s** *(expected baseline)* | 84 min | 25 min | 25 min | **134 min** | **50 min** |
| **70 TFLOP/s** *(compiled / custom)* | 66 min | 19 min | 19 min | **105 min** | **39 min** |

> **Design Principle:** Treat the Stage 1 `1B` checkpoint as a **frozen, reusable foundation** for every future architecture/gate/bias experiment. That keeps the one-time base run within ~1.1–1.7 hr and brings every subsequent matched experiment (Stage 2A + control) down to **~39–60 min**.

### Key Gaps to Close Before Training
1. **Tokenizer (`8,192` byte-fallback BPE):** `proof-pile-2/tokenizer.model` is Llama's 32K SentencePiece tokenizer, which would blow the embedding budget (`16.4M` vs `4.2M`). We must train a dedicated 8,192-vocab byte-fallback BPE tokenizer with single-digit splitting.
2. **Data Mix (60% English prose / 30% Code / 10% Arithmetic & State-Tracking):**
   - `popos:~/Projects/trainingdata/proof-pile-2/` already covers math/scientific prose and math code (`algebraic-stack` = 11B tokens), but lacks **general English prose** and **synthetic arithmetic/state-tracking**.
   - Plan: pull a small (~3 GB / ~2B token) **FineWeb-Edu** slice for clean English prose, optionally build `hula_custom` per [TRAINING_DATA_PLAN.md](TRAINING_DATA_PLAN.md) to blend with `algebraic-stack`, and write a fast **Rust** generator for deterministic arithmetic + state-tracking train/eval/OOD sets.
3. **Pass-2 Hybrid Attention Kernel:** Must fuse Pass-1 global causal KV + Pass-2 local 256-token causal KV into a **single softmax** with **full gradients** and **identical masks** across training, prefill, and decode — without materializing `[B, H, 4096, 8192]` in VRAM.

---

## 2. Exact Architecture & Math Contract

### 2.1 Layer Layout & Parameter Accounting

Execution path: `Embed -> 2 Input Blocks -> (4 Shared Core Blocks × 2 Passes) -> 2 Output Blocks -> Final RMSNorm -> Tied LM Head`

- **Dimensions:** `d_model = 512`, `d_ff = 1,536` (SwiGLU), `n_q_heads = 8`, `n_kv_heads = 4` (GQA 2:1), `d_head = 64`, bias-free projections throughout.
- **Positions & Vocab:** `vocab_size = 8,192` (byte-fallback BPE including specials), tied input/output embedding (`[8192, 512]`, no output bias), `context_len = 4,096`, RoPE `base = 10,000` (identical token positions `0..T-1` on both passes).
- **Normalization & Regularization:** Pre-RMSNorm (`eps = 1e-6`), two learned scale vectors per distinct block, final RMSNorm, `dropout = 0.0`.

| Component | Formula / Shape | Distinct Params |
| --- | --- | ---: |
| Tied Embedding / LM Head | `8,192 × 512` | `4,194,304` |
| Attention projections (per block) | `Q: 512×512`, `K: 512×256`, `V: 512×256`, `O: 512×512` | `786,432` |
| SwiGLU MLP (per block) | `W_gate, W_up: 512×1,536`, `W_down: 1,536×512` | `2,359,296` |
| Block RMSNorms (per block) | `2 × 512` | `1,024` |
| **8 Distinct Blocks Subtotal** | `8 × 3,146,752` | **`25,174,016`** |
| Final RMSNorm | `512` | `512` |
| Residual Update Gates (Stage 2A) | `4 core × 2 passes × 2 branches × (512 + 1)` | `8,208` |
| **Total (Loop30)** | | **`29,377,040`** |

*(Stage 1 base before adding gates: `29,368,832` parameters.)*

### 2.2 Gated Residual Updates (Core Layers Only)

For each core block $l \in \{0,1,2,3\}$, pass $p \in \{1, 2\}$, and branch $m \in \{\text{attn}, \text{mlp}\}$:

```text
z = RMSNorm_{l,m}(x)                             # shared norm across passes
g = sigmoid(z @ w_{l,p,m} + b_{l,p,m})           # scalar per token: shape [B, T, 1]
x = x + g * F_{l,m}(z, pass=p)                   # shared weights across passes
```

- **Initialization at Stage 2A conversion:**
  - `w_{l,p,m} = 0` (`zeros(512)`)
  - `b_{l,1,m} = +4.59512` $\implies \sigma(+4.59512) \approx 0.99$ (preserves pretrained Pass-1 path)
  - `b_{l,2,m} = -4.59512` $\implies \sigma(-4.59512) \approx 0.01$ (starts Pass 2 nearly closed)
- **Invariant check at conversion step 0:** Before taking any Stage 2A optimizer step, verify that the converted 2-pass model reproduces the Stage 1 validation loss within a tiny delta (confirming near-identity initialization).

### 2.3 Pass-2 Hybrid Attention & KV Cache Contract

- **Input/Output blocks & Core Pass 1:** Standard causal GQA with RoPE (`positions = 0..T-1`). During Pass 1, each core layer $l$ retains $(K^{(1)}_l, V^{(1)}_l)$ with gradients attached during training (and cached in the persistent Pass-1 global KV cache during inference).
- **Core Pass 2 (layer $l$):** Single softmax over concatenated Pass-1 global KV + Pass-2 local KV (`W = 256`, inclusive of current token, overlapping positions allowed):
  - For query position $q \in [0, T-1]$:
    - Attends to $(K^{(1)}_{l,s}, V^{(1)}_{l,s})$ for all $0 \le s \le q$.
    - Attends to $(K^{(2)}_{l,s}, V^{(2)}_{l,s})$ for all $\max(0, q - 255) \le s \le q$.
    - Both sets share **one softmax denominator** per query position and head.
  - **Training & Prefill implementation (primary):** PyTorch **`FlexAttention`** (`torch.nn.attention.flex_attention` + `create_block_mask`) over concatenated `K_cat = cat([K1, K2], dim=seq)` and `V_cat = cat([V1, V2], dim=seq)` of length `2T`, with mask:
    ```python
    def pass2_mask(b, h, q_idx, kv_idx):
        is_p1 = kv_idx < T
        p1_ok = kv_idx <= q_idx
        s = kv_idx - T
        p2_ok = (s <= q_idx) & ((q_idx - s) < 256)
        return torch.where(is_p1, p1_ok, p2_ok)
    ```
    - Because `BlockMask` skips completely masked tiles, the Pass-2 half only executes ~2 tiles per query tile (~12.5% extra tiles vs causal), avoids materializing `[B, H, T, 2T]`, supports GQA (`enable_gqa=True`), and computes **exact full gradients** through both `K1/V1` and `K2/V2`.
  - **Fallback policy (IMPORTANT — no detached LSE merge!):** Do **NOT** use a naive two-call FlashAttention + log-sum-exp (LSE) merge for training. While its forward output matches a single softmax, standard FlashAttention's backward pass **ignores gradients arriving through the returned LSE values**, silently zeroing cross-branch score gradients (`dO/ds1`, `dO/ds2`). Keep **`FlexAttention`** as the primary implementation; if a fallback or custom Triton/CUDA Pass-2 kernel is ever needed, it must either fuse both KV banks into one backward pass or implement an exact custom autograd backward that propagates `dL/d(LSE)`, and **must pass the 2-key gradient test below** before being enabled.
  - **Single-token decode at step $t$:**
    1. Input blocks 0–1 update their causal KV caches.
    2. Core blocks 0–3 run **Pass 1** on token $t$, appending $(K^{(1)}_{l,t}, V^{(1)}_{l,t})$ to each core layer's global KV cache (length $t+1$).
    3. Core blocks 0–3 run **Pass 2** on token $t$, appending $(K^{(2)}_{l,t}, V^{(2)}_{l,t})$ to a 256-slot ring buffer (length $\min(t+1, 256)$), then running single-softmax SDPA over `[global_KV_l, local_KV_l]` (no mask needed since all cached keys are valid).
    4. Output blocks 0–1 update their causal KV caches.
  - **Mandatory Parity & Gradient Unit Tests:**
    1. **2-Key Cross-Branch Softmax Gradient Test:** Give branch 1 a single key (`score = s1`, `value = 0`) and branch 2 a single key (`score = s2 = s1`, `value = 1`). Assert `output == 0.5`, **`dO/ds1 == -0.25`**, and **`dO/ds2 == +0.25`** (a detached LSE merge silently returns `0` for both!).
    2. **Full Sequence & Cache Parity (`T = 600 > 256`):** Assert FP32 logits AND all input gradients (`dQ`, `dK1`, `dV1`, `dK2`, `dV2`) match (`max_abs_diff < 1e-5`) across: (a) naive dense `[T, 2T]` reference, (b) `FlexAttention` training forward/backward, and (c) prefill `300` + incremental decode `300`.

---

## 3. Data & Tokenizer Pipeline

### 3.1 Proposed Mix & Concrete Sources

Target training budget across the full experiment: **~1.5B unique tokens** (1.0B Stage 1 + 200M Stage 2A + 295M Stage 2B — note Stage 2A and 2B share the same post-1B token stream so both see identical unseen data; 1.3B training tokens + ~15M held-out validation tokens is sufficient, with 2.0B+ prepared for headroom).

| Domain Bucket | Mix Weight | Target Prepared Tokens | Primary Source(s) on `popos` | Validation / Eval Holdout |
| --- | ---: | ---: | --- | --- |
| **English Prose** | **60%** | ~1.2B–1.5B | **Recommended:** Download ~3 GB (~1.5B–2B tok) shard slice of `HuggingFaceFW/fineweb-edu` (`sample-10BT`) into `trainingdata/english_prose/`. *(Optional blend: e.g. 50% FineWeb-Edu + 10% `proof-pile-2/open-web-math` + `hula_custom/docs_corpus`.)* | Dedicated held-out shard(s) (~5M tok) |
| **Code** | **30%** | ~600M–800M | `proof-pile-2/algebraic-stack/train` (already on `popos`, 11B tok) + optionally `hula_custom/code_corpus` (~65–70M tok from [TRAINING_DATA_PLAN.md](TRAINING_DATA_PLAN.md)) | `algebraic-stack/validation` + `hula_custom/holdout_native` (zero-contamination pre-2025 human code) |
| **Arithmetic & State-Tracking** | **10%** | ~200M–300M | **Custom Rust generator** (`crates/hula-synth`) writing deterministic train / val-ID / val-OOD splits | Strict seed- & depth-disjoint exact-match suites |

> **Offline Fallback Option:** If you want zero external downloads for v0.1, `proof-pile-2/open-web-math` + `proof-pile-2/arxiv` can temporarily fill the 60% prose bucket, though general English fluency will skew strongly toward STEM/LaTeX compared to the Loop30 spec.

### 3.2 Synthetic Arithmetic & State-Tracking Suite (`crates/hula-synth`)

This 10% bucket directly powers Loop30's acceptance benchmark and tests whether Pass 2 learns genuine iterative computation (per [docs/papers/looped_transformers_report.md](docs/papers/looped_transformers_report.md)):

| Task Family | Why It Tests Looping | Training Distribution | Held-Out ID Eval | Held-Out OOD (Depth/Length) Eval |
| --- | --- | --- | --- | --- |
| **Multi-digit Arithmetic** | Carry propagation & digit alignment without CoT | `+`, `-` (2–8 digits), `×` (2×2 to 4×3 digits), `mod p`, chained 2–5 op expressions | Same ranges, disjoint seeds | 9–12 digit `+`/`-`, 6–8 op chains |
| **Group Word / Permutation Tracking ($S_5$)** | Non-solvable group (`NC^1`-complete); classic depth barrier for shallow transformers | Compose 4–16 permutations in $S_5$ (query final state or specific element) | 4–16 steps, disjoint | 17–24 steps |
| **Variable Assignment & Mutation** | Register state updates, aliasing, conditionals | 4–16 statements over 4–8 variables (`a=3; b=a+2; a=b-1; ... -> a?`) | 4–16 statements | 17–24 statements |
| **Multi-Hop Pointer Chasing / KV Graph *(Flagship)*** | Decouples sequential dependency depth from prompt length | 2–6 hops over shuffled mappings padded to varied prompt lengths (`128`–`1024` tok) | 2D grid: `{128, 256, 512, 1024}` tok × `{2, 4, 6}` hops | 2D grid: `{128, 256, 512, 1024}` tok × `{8, 10}` hops |
| **Modular Counter / Dyck-k Stack State** | Finite-state & bounded-stack tracking | Sequences of length 16–64, depth 2–6 | Same range | Length 65–128, depth 7–8 |

- **Flagship 2D Depth-vs-Length Benchmark (Pointer Chasing Matrix):** Generate fixed-token-length prompts at `{128, 256, 512, 1024}` tokens across `{2, 4, 6, 8, 10}` dependent hops by filling unused space with irrelevant distractor mappings. Plotting `Loop30 accuracy − Baseline accuracy` as a 2D heatmap isolates whether recurrence helps increasingly as **reasoning depth** grows at **constant prompt length**.
- **Format:** Compact, unambiguous text prompts with explicit answer delimiter (e.g. `... = <answer><|eos|>`), **no chain-of-thought** on the core exact-match set so computation must occur inside the transformer's hidden passes. (Optionally include a small fraction of trace-supervised examples only in a later ablation, NOT in the v0.1 baseline.)
- **Anti-leakage:** Separate PRNG seeds (`train`, `val_id`, `val_ood`) + exact-string deduplication of eval prompts against train.

### 3.3 Dedicated 8,192-Vocab Byte-Fallback BPE Tokenizer

- **Tooling:** Train in Rust/Python (`tokenizers` crate/package, byte-level BPE with `ByteFallback`) on a balanced ~200 MB sample reflecting the exact **60 / 30 / 10** domain mix.
- **Exact Vocab Size:** `8,192` tokens total:
  - Reserved specials (8 tokens, IDs `0..7`): `<|bos|>`, `<|eos|>`, `<|pad|>`, plus 5 reserved slots (`<|rsv0|>`..`<|rsv4|>`).
  - 256 byte fallback tokens + 7,928 learned BPE merges.
- **Pre-tokenization rule:** Split digits individually (`[0-9]`, Llama-3 style) so arithmetic tokens align cleanly per digit without multi-digit merge artifacts, and preserve indentation/newlines cleanly for code.
- **Verification:** Confirm `vocab_size == 8192`, 100% lossless round-trip encode/decode on UTF-8 English, code, LaTeX, and synthetic samples, and log bytes/token compression ratio per domain.

### 3.4 Fast Pre-Tokenized Binary Shards (`crates/hula-pack`)

- Since `vocab_size = 8,192 < 65,535`, store all token IDs as **`uint16`** flat memory-mapped shards (`.bin`, ~100M tokens / 200 MB per shard) with a small JSON manifest.
- Total size for 2B tokens on NVMe: **~4.0 GB** — zero decompression or tokenization overhead during GPU training.
- Separate shard directories per domain (`prose/`, `code/`, `synth/`) allow the Python dataloader to mix **60 / 30 / 10** dynamically at sequence boundaries (`4,096` tokens + 1 target token per sample, EOS-separated) with exact deterministic offsets so Stage 1 (`0..1B`) and Stage 2 (`1B..1.3B`) never overlap.

---

## 4. Training Recipe, FLOP Accounting & Control Design

### 4.1 Hyperparameters (Exact Loop30 Spec)

| Setting | Stage 1: Base (1-pass) | Stage 2A: Loop30 Conversion (2-pass) | Stage 2B: Control (1-pass continued) |
| --- | --- | --- | --- |
| **Init** | Random (`N(0, 0.02)`, resid out `× 1/sqrt(16)`) | Stage 1 step `7,630` + 16 gates (`+4.595` / `-4.595`) | Stage 1 step `7,630` (unchanged) |
| **Executed Blocks** | 8 (2 in + 4 core + 2 out) | 12 (2 in + 4 core × 2 + 2 out) | 8 (2 in + 4 core + 2 out) |
| **Tokens** | `1,000,000,000` (1B) | `200,000,000` (200M) | **`295,400,000`** (full-FLOP matched) |
| **Batch Size** | `131,072` tok (`32 × 4,096`) | `131,072` tok (`32 × 4,096`) | `131,072` tok (`32 × 4,096`) |
| **Micro-batch × Accum** | `4 × 8` (or `8 × 4` after VRAM bench) | `4 × 8` | `4 × 8` (or `8 × 4`) |
| **Total Steps** | `7,630` | `1,526` | `2,254` *(primary FLOP-matched control; also eval `2,180` for `6N`)* |
| **Precision / Backprop** | BF16 autocast, FP32 master/opt, full backprop | BF16 autocast, FP32 master/opt, full backprop | BF16 autocast, FP32 master/opt, full backprop |
| **Optimizer** | AdamW (`0.9, 0.95`, `eps=1e-8`) | Fresh AdamW (`0.9, 0.95`, `eps=1e-8`) | Fresh AdamW (`0.9, 0.95`, `eps=1e-8`) |
| **Weight Decay** | `0.1` (excl. norms) | `0.1` (excl. norms & **all 16 gates**) | `0.1` (excl. norms) |
| **Grad Clip** | Global L2 norm `1.0` | Global L2 norm `1.0` | Global L2 norm `1.0` |
| **LR Schedule** | Warmup `200` -> Peak `3e-4` -> Cosine to `3e-5` | Warmup `50` -> Peak `1e-4` -> Cosine to `1e-5` | Warmup `50` -> Peak `1e-4` -> Cosine to `1e-5` |

> **Critical Implementation Detail (Weight Decay):** Explicitly exclude **both** `gate.w` and `gate.b` (plus all RMSNorm weights) from weight decay! Decaying `gate.b` pulls `+4.595 / -4.595` toward `0`, artificially forcing gates toward `0.5` before gradients can steer them.

### 4.2 Exact FLOP-Matching Math & Control Fairness (`T = 4,096`)

At `d_model = 512` and `T = 4,096`, attention FLOPs are ~36–38% of total training FLOPs and must be counted alongside `6N` matmul FLOPs:

- **1-pass (8 blocks):**
  - Matmuls (`6 × 29.36M`): `176.2 MFLOPs/tok`
  - Causal attention (`8 × 6 × T × D`): `100.7 MFLOPs/tok`
  - **Total:** `276.9 MFLOPs/tok`
- **2-pass (12 blocks):**
  - Matmuls (`6 × 41.94M`): `251.7 MFLOPs/tok`
  - Attention: 8 causal layers (`100.7`) + 4 Pass-2 hybrid layers (`4 × 6 × (T + 2W) × D = 56.6`) = `157.3 MFLOPs/tok`
  - **Total:** `409.0 MFLOPs/tok`
- **FLOP Ratio (2-pass / 1-pass):**
  - **Full analytical (`T = 4,096`):** `409.0 / 276.9 = 1.477×` $\implies$ **Stage 2B (primary control)** trains for **`295.4M` tokens** (`2,254` steps) with its full cosine decay to `1.0e-5`.
  - **Matmul-only (`6N`):** `251.7 / 176.2 = 1.428×` $\implies$ `285.7M` tokens (`2,180` steps, near the end of Stage 2B's decay).
- **LR Fairness for Token-Matched Comparison:** Do **not** treat Stage 2B's mid-schedule checkpoint at step `1,526` as a rigorous token-matched comparison — at step `1,526`, Stage 2A has finished decaying to `1.00e-5` while Stage 2B is still at `3.21e-5`! Keep **FLOP-matched Stage 2B** as the primary acceptance result; if we also want a rigorous token-matched comparison, run a dedicated **optional Stage 2C** (`200M` tokens / `1,526` steps, 1-pass continued base with its own completed cosine decay to `1.00e-5`, costing only ~13–20 min).

---

## 5. Telemetry, Live Dashboard & Acceptance Suite

### 5.1 Live Training Telemetry (Append-Only JSONL, Every 10–25 Steps)
Every training run writes a flushed append-only log to `runs/<run_id>/metrics.jsonl` (plus `runs/<run_id>/config.json` and `runs/<run_id>/evals.jsonl`) so the dashboard and post-hoc scripts read a single source of truth with zero training overhead:

- **Progress & Compute:** `step`, `tokens_seen`, `cumulative_flops`, `wall_sec`, `eta_sec`.
- **Loss:** Raw & EMA train loss; periodic val loss overall and broken down by domain (`prose`, `code`, `synth`).
- **Throughput & Hardware:** `tok/s`, step time (ms), achieved TFLOP/s (MFU), allocated/peak VRAM (MiB), GPU temp (°C), power draw (W / 300W), and GPU utilization via `pynvml`.
- **Stability & Optimization:** Learning rate, global grad norm, and per-group grad norms (`embeddings`, `in/out blocks`, `core blocks`, `gates`), plus residual stream RMS norms after each block/pass.
- **Recurrence, Gate & Residual-Update Health (Stage 2A):**
  - Per-layer (`0..3`), per-pass (`p1`, `p2`), per-branch (`attn`, `mlp`) stats for all 16 gates: `mean`, `std`, `p10`, `p90` of `sigmoid(w^T z + b)`, plus `||w||_2` and bias `b`.
  - **Effective Relative Residual Update:** $\text{Relative update} = \operatorname{RMS}(g \cdot F(z)) / \operatorname{RMS}(x)$ per core layer, pass, and branch (a small gate like `0.03` can still produce a large update if `F(z)` grows!).
  - **Cross-Pass Update Cosine Similarity:** $\cos(g^{(1)} F(z^{(1)}),\; g^{(2)} F(z^{(2)}))$ per core layer and branch (reveals whether Pass 2 reinforces, cancels/corrects, or acts orthogonally to Pass 1).
- **Pass-2 Local Attention Mass Diagnostic (Periodic, Every ~100–200 Steps on a Fixed 4K Diagnostic Batch):**
  - Because Pass 2 shares one softmax across `t+1` global Pass-1 keys + `min(t+1, 256)` local Pass-2 keys, uniform scores give expected Pass-2 local attention mass of **`50%` @ `t=256` -> `33.3%` @ `512` -> `20%` @ `1,024` -> `11.1%` @ `2,048` -> `5.9%` @ `4,096`**.
  - Periodically compute exact Pass-2 local probability mass vs. context position bucket (per core layer & head) on a small diagnostic batch to test whether local attention gets drowned out at long contexts or whether the model learns to compensate.

### 5.2 Live Training Dashboard (`hula/dashboard.py`)

A lightweight, self-hosted local web dashboard running on `popos` (no cloud accounts or SaaS lock-in), viewable from your Mac over SSH port forwarding:

```bash
# On popos (starts once and watches all runs under runs/)
uv run python -m hula.dashboard --runs-dir runs --port 8787

# On your Mac (then open http://localhost:8787)
ssh -L 8787:127.0.0.1:8787 popos
```

- **Architecture:** Single lightweight Python server (`FastAPI` or stdlib `http.server` + Server-Sent Events / 2s polling over `runs/*/metrics.jsonl`) serving a fast, zero-build single-page HTML/JS dashboard (Canvas/SVG charts via bundled `uPlot` or `Chart.js` — works completely offline). Decoupled from `train.py` so restarting the UI never interrupts training, and training crashes never kill your historical plots.
- **Core Panels:**
  1. **Active Run & GPU Status Bar:** Live run state, step/token progress bar, ETA, `tok/s`, MFU (%), VRAM (`used / 16.3 GiB`), GPU temp & power (`W / 300W`), plus active `hula/kernels/` backend map.
  2. **Loss & Perplexity Overlay (Multi-Run Comparison):** Plot Stage 1, Stage 2A (Loop30), and Stage 2B (1-pass control) on the same chart with a **toggleable X-axis (`Steps` | `Tokens` | `Cumulative FLOPs` | `Wall-Clock`)**, EMA smoothing slider, log-scale toggle, and per-domain val-loss tabs (`overall`, `prose`, `code`, `synth`).
  3. **Loop30 Gate & Residual Update Dynamics Panel (Hero View):**
     - 16-trace chart of mean `sigmoid(w^T z + b)` grouped by pass (`Pass 1` vs `Pass 2`) and branch (`Attn` vs `MLP`) — lets you watch Pass-2 gates wake up from `0.01` in real time.
     - Gate selectivity (`std`, `p90 - p10`), `||w||_2`, and bias `b` trajectories.
     - **Relative Update (`RMS(g*F(z)) / RMS(x)`)** and **Pass-1 / Pass-2 Update Cosine Similarity** curves so we see how much Pass 2 actually moves the residual stream and in what direction.
  4. **Pass-2 Local Attention Mass vs. Context Position Panel:** Live chart plotting measured Pass-2 local attention probability mass across positions `0..4096` (per core layer/head) overlaid against the uniform-score reference curve (`50% -> 5.9%`).
  5. **Optimization & Stability Panel:** LR curve, per-group gradient norms (flags spikes early), and layer/pass residual RMS norms (flags recurrent blowup or collapse).
  6. **Eval, Pointer-Chasing Heatmap & Gate-Ablation Scoreboard:** Populated from `evals.jsonl` as checkpoints finish — showing ID/OOD exact-match tables, the **2D Pointer-Chasing (`Loop30 − Baseline`) Depth × Length Heatmap**, the **4-way Gate Selectivity Ablation table**, and inference latency/KV stats.
- **Optional Integrations (Zero-Lock-In):**
  - **Terminal HUD:** Compact `rich` live progress bar in the SSH terminal running `train.py`.
  - **TensorBoard mirror (optional flag `--tb`):** Emit standard TensorBoard scalars alongside `metrics.jsonl` if you ever want to inspect runs there too.

### 5.3 Acceptance Check & Scientific Diagnostics (Learn Something Even If Loop30 Loses!)

Compare **Loop30 (Stage 2A)** vs. **Continued 1-pass Base (Stage 2B, FLOP-matched)** and **Stage 1 Base** *(plus optional Stage 2C token-matched control)*:

1. **Held-Out Loss (Cross-Entropy / Perplexity):**
   - Overall 60/30/10 held-out val loss
   - Per-domain val loss: English prose, Code (`algebraic-stack` val + `hula_custom/holdout_native`), Synthetic (`val_id` & `val_ood`)
2. **Arithmetic & State-Tracking Exact Match + Flagship 2D Pointer-Chasing Heatmap (Greedy Decode):**
   - Exact-match accuracy per task family on both **ID** and **OOD depth/length** splits (500–1,000 examples per family).
   - **Flagship 2D Heatmap:** `Loop30 − Stage 2B` exact-match delta across **Prompt Length** `{128, 256, 512, 1024}` × **Dependent Hops** `{2, 4, 6, 8, 10}` (distractor-padded to identical token counts).
3. **Latency & Peak Memory (RTX 5070 Ti, BF16, `B = 1`):**
   - Prefill latency (ms) and throughput (tok/s) at `T = 512, 2048, 4096`
   - Single-token decode latency (ms/tok and tok/s) across cache lengths `256 -> 4096`
   - Verified persistent KV cache footprint (~33 MiB at 4K) + peak GPU memory during training, prefill, and decode
4. **4-Way Zero-Training Gate Selectivity Ablation (Same Trained Stage 2A Checkpoint):**
   Run held-out loss + flagship exact-match eval under four inference configurations with **zero extra training**:

   | Inference Configuration | What It Isolates |
   | --- | --- |
   | **1. Normal learned gates** | Full Loop30 performance |
   | **2. Pass 2 disabled (`g_p2 = 0`)** | Value of the second recurrent pass |
   | **3. Calibrated constant mean gates** | Value of **token-adaptive** gating vs. simpler static scalar gates |
   | **4. Token-shuffled gates (within each branch/seq)** | Whether the model routes Pass-2 updates to the *right* tokens |

5. **Additional Loop Diagnostics (Fast ~5 min Eval):**
   - **Local Attention Mass vs. Context Length:** Final layer/head curves (`256 -> 4096`) to see if Pass-2 local KV gets drowned out by Pass-1 global KV.
   - **Token-Adaptive Gate Inspection & Flip Rate:** Compare mean Pass-2 gate openness & relative update on prose vs. code vs. arithmetic/pointer-chasing answer tokens, plus Pass-1 -> Pass-2 top-1 prediction flip rate.

---

## 6. Custom Kernel Architecture & DeepSeek 4.1 Flash Workflow

PyTorch stays as the **outer training harness** (autograd, AdamW, checkpointing, profiling, exact reference math) while hot GPU operators sit behind a **pluggable kernel registry** (`hula/kernels/`). This lets custom CUDA (`.cu` compiled for `-arch=sm_120` via CUDA 13.2) or Triton (`.py`) kernels generated by **DeepSeek 4.1 Flash** drop in cleanly, one op at a time, with automated correctness and speedup gating.

### 6.1 Three-Backend Kernel Registry (`hula/kernels/`)

Every hot operator implements a uniform contract with three selectable backends (configured globally or per-op, e.g., `--kernels custom` or `--kernel-pass2-attn custom --kernel-rmsnorm-gate custom`):

| Backend | Purpose | Integration Mechanism |
| --- | --- | --- |
| `ref` | Simple PyTorch FP32/BF16 reference (ground truth for unit tests & grad checks) | Pure PyTorch ops |
| `torch` | Fast baseline (`torch.compile` + `FlexAttention` / FlashAttention) | PyTorch Inductor |
| `custom` | DeepSeek 4.1 Flash CUDA (`.cu`) or Triton (`.py`) kernels | Registered via `torch.library.custom_op` + `register_autograd` (zero `torch.compile` graph breaks) |

> **Active Backend Provenance:** Every run logs its exact per-op kernel map in `runs/<run_id>/config.json` and displays it in the dashboard header, making it effortless to verify that `custom` matches `torch` loss curves while improving `tok/s` and MFU.

### 6.2 Ranked Custom Kernel Targets for Loop30

Because Loop30 is narrow (`D = 512`) and executes 12 blocks with a non-standard Pass-2 attention + 16 scalar gates, memory-bandwidth and launch overhead dominate:

| Priority | Kernel Target | Why It Wins on RTX 5070 Ti (`sm_120`) |
| :---: | --- | --- |
| **1** | **Fused Pass-2 Hybrid Attention** *(train fwd+bwd + single-token decode)* | Single softmax over Pass-1 global causal KV + Pass-2 local 256-token causal KV (GQA `8Q/4KV`, `d_head=64`, overlapping positions). Especially huge win for single-token FlashDecoding over `[global_KV, ring_256]`. |
| **2** | **Fused Pre-RMSNorm + Scalar Gate** (`z = RMSNorm(x)`, `g = sigmoid(z @ w + b)`) | Reads `x` from HBM once instead of twice across 16 core-branch invocations per step; clean ~100-line CUDA warp-reduction kernel (`__nv_bfloat16`) with straightforward backward pass. |
| **3** | **Fused Gated Residual Add + Next RMSNorm**, **Fused SwiGLU**, & **Fused GQA RoPE** | Cuts HBM round-trips and kernel launches across all 12 executed blocks (`D = 512`, `D_ff = 1,536`, `d_head = 64`). |
| **4** | **Fused Chunked Cross-Entropy** (`V = 8,192`) | Computes CE loss + logits gradient in chunks without materializing `[B*T, 8192]` FP32 logits (~0.5–1 GiB VRAM saved, faster LM head). |

### 6.3 Automated Kernel Gatekeeper (`hula/kernels/verify.py`)

Any candidate kernel produced by DeepSeek 4.1 Flash goes into `hula/kernels/custom/<op_name>/` and must clear a 5-stage automated check on `popos` before entering training:

```bash
uv run python -m hula.kernels.verify --op pass2_attn --sanitizer
```

1. **Build Check:** Compiles `.cu` via `nvcc 13.2` (`-arch=sm_120`, `--use_fast_math` off by default for parity) + `ninja`, or JIT-compiles Triton.
2. **Forward Parity:** Checks output vs. `ref` across edge shapes (`T = 1, 17, 255, 256, 257, 600, 4096`, non-contiguous inputs) in FP32 and BF16; asserts zero NaNs/Infs.
3. **Backward Gradient Parity:** Checks **every** gradient tensor (`dQ, dK1, dV1, dK2, dV2`, `dx, dw_norm, dw_gate, db_gate`, etc.) against PyTorch autograd within strict `atol/rtol` bounds — including the **2-key cross-branch softmax gradient test** (`v1=0, v2=1, s1=s2` $\implies$ `dO/ds1 = -0.25`, `dO/ds2 = +0.25`) for any Pass-2 attention kernel!
4. **Memory Safety (`--sanitizer`):** Runs NVIDIA `compute-sanitizer --tool memcheck` on `popos` to catch out-of-bounds or race bugs in raw CUDA kernels.
5. **Speedup Gate:** Microbenchmarks median latency (µs) and achieved GB/s or TFLOP/s against `backend="torch"` (`torch.compile`) — **only promote a custom kernel if it passes parity AND beats the `torch.compile` baseline.**

---

## 7. Repository Layout & Toolchain Architecture

Keep the repo cleanly separated into Python (`uv`, PyTorch) for GPU modeling/training, CUDA/Triton plugins for DeepSeek 4.1 Flash kernels, and Rust (`cargo`) for fast data generation/tokenization/sharding:

```text
hula/
├── pyproject.toml                  # uv-managed Python 3.12 project (PyTorch cu130, ninja, triton, tokenizers, pynvml, rich)
├── Cargo.toml                      # Rust workspace for high-speed data tools
├── crates/
│   ├── hula-synth/                 # Deterministic arithmetic & state-tracking generator (train/val_id/val_ood)
│   └── hula-pack/                  # Parallel .jsonl.zst -> 8,192-BPE -> uint16 .bin shard packer
├── hula/
│   ├── config.py                   # Loop30ModelConfig, KernelConfig & TrainConfig (validated against exact param count)
│   ├── model.py                    # Loop30Transformer (1-pass & 2-pass gated, KV decode; dispatches through hula/kernels)
│   ├── kernels/
│   │   ├── registry.py             # Per-op backend switch (ref / torch / custom) + torch.library.custom_op wrappers
│   │   ├── reference.py            # Ground-truth PyTorch ref ops (Pass-2 attn, RMSNorm+Gate, SwiGLU, RoPE, CE)
│   │   ├── torch_ops.py            # FlexAttention + torch.compile baseline ops (strict grad-checked)
│   │   ├── custom/                 # DeepSeek 4.1 Flash CUDA (.cu) & Triton (.py) kernels, one folder per op
│   │   └── verify.py               # Automated build, fwd/bwd parity, compute-sanitizer & speedup gatekeeper
│   ├── data.py                     # Memory-mapped uint16 multi-domain mixer (60/30/10, deterministic resume)
│   ├── telemetry.py                # Flushed JSONL logger, pynvml GPU stats, gate/norm collectors, optional --tb mirror
│   ├── dashboard.py                # Local web UI (port 8787) for live loss, FLOP-aligned comparison & 16-gate views
│   ├── train.py                    # Unified Stage 1 / Stage 2A / Stage 2B trainer + rich terminal HUD
│   ├── eval.py                     # Held-out loss, greedy exact-match suite, gate diagnostics
│   └── bench.py                    # Prefill/decode latency, KV cache & peak VRAM profiler
├── tests/
│   ├── test_param_count.py         # Asserts exact 29,377,040 / 29,368,832 params & weight-decay groups
│   ├── test_pass2_attention.py     # Asserts FP32 parity: naive ref vs FlexAttention vs prefill+decode (T=600)
│   ├── test_gate_init.py           # Asserts step-0 conversion near-identity & full gradient flow to K1/V1/gates
│   └── test_kernels.py             # Runs kernel registry parity checks across all enabled custom ops
├── scripts/
│   ├── train_tokenizer.py          # Trains & verifies 8,192 byte-fallback BPE tokenizer
│   └── sync_to_popos.sh            # Syncs code/configs to popos:~/Projects/hula
└── runs/                           # Checkpoints, metrics JSONL, eval reports (on popos)
```

---

## 8. Phased Execution Roadmap

### Phase 0 — Environment & Blackwell (`sm_120`) Verification on `popos` (~30 min)
- **Verified already installed on `popos` (no system upgrades needed):** Driver `595.104.02`, CUDA Toolkit `13.2` (`/usr/local/cuda-13.2`, `nvcc V13.2.86`), `gcc`/`g++ 11.4.0`, `cmake`, `make`, `rustc 1.94.1`, `uv 0.11.32`, and `uv` Python `3.12.12`.
- **Project `uv` setup on `popos` (`~/Projects/hula`):**
  - Set `CUDA_HOME=/usr/local/cuda-13.2` and `PATH="/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"` so `nvcc 13.2` always shadows Ubuntu's legacy `/usr/bin/nvcc` (11.5).
  - Install isolated Python `3.12` venv via `uv` with **PyTorch `cu130`** (aligns CUDA major version `13` with `nvcc 13.2` for clean `torch.utils.cpp_extension` CUDA builds; fallback to standalone `nvcc` `.so` if needed) + **`ninja`** (not installed globally; required for fast CUDA extension builds), `triton`, `tokenizers`, `nvidia-ml-py`, `rich`, `pytest`.
- Run a 20-line smoke benchmark on the RTX 5070 Ti verifying:
  - `torch.cuda.get_device_capability() == (12, 0)`
  - BF16 matmul TFLOP/s
  - A tiny test CUDA `.cu` compile with `nvcc -arch=sm_120` + `ninja`
  - `torch.compile` + `FlexAttention` forward/backward with the exact `pass2_mask` at `B=4, T=4096`, **including the 2-key cross-branch softmax gradient test** (`dO/ds1 = -0.25`, `dO/ds2 = +0.25`).

### Phase 1 — Data Prep, Tokenizer & Binary Shards (~1–2 hr)
1. **English Prose:** Download ~3 GB (~1.5B–2B tokens) of FineWeb-Edu (`sample-10BT` parquet slice) to `popos:~/Projects/trainingdata/english_prose/`.
2. **Code:** Point to `proof-pile-2/algebraic-stack/` (and optionally run [TRAINING_DATA_PLAN.md](TRAINING_DATA_PLAN.md) to add `hula_custom/code_corpus` + `holdout_native`).
3. **Synthetic (`hula-synth`):** Build Rust generator and generate ~250M training tokens + disjoint `val_id` and `val_ood` eval sets.
4. **Tokenizer:** Train and validate the exact `8,192`-vocab byte-fallback BPE tokenizer (`digit-split` enabled).
5. **Shard Packing (`hula-pack`):** Tokenize all three domains into `uint16` `.bin` shards under `popos:~/Projects/trainingdata/loop30_shards/`.

### Phase 2 — Model, Kernel Registry, Dashboard & Unit Verification (~2.5–3.5 hr)
- Implement `Loop30Transformer` dispatching hot ops through `hula/kernels/registry.py` (`ref` / `torch` / `custom`), supporting:
  - `mode="one_pass"` (Stage 1 & Stage 2B)
  - `mode="two_pass_gated"` (Stage 2A, loaded from Stage 1 checkpoint with `+4.595 / -4.595` gate init)
  - Full KV-cache prefill + incremental decode matching the exact Pass-2 hybrid attention contract.
- Build `hula/kernels/verify.py`, `hula/telemetry.py`, and `hula/dashboard.py` so both the kernel gatekeeper and live dashboard are ready **before** pilot training.
- Pass all unit tests before launching any real training run:
  - Exact parameter count (`29,377,040` / `29,368,832`)
  - Exact Pass-2 attention forward & backward parity: **2-key cross-branch softmax gradient test** (`dO/ds1 = -0.25`, `dO/ds2 = +0.25`) + full `T=600` parity across naive ref, `FlexAttention`, and prefill+decode
  - Exact gradient flow test (verify non-zero grads on Pass-1 `K1/V1` arriving from Pass-2 attention, and on all 16 gates)
  - Weight-decay exclusion check (`norms` and `gates` strictly `wd = 0.0`)
  - **100-step micro-overfit & throughput benchmark** on RTX 5070 Ti (`backend="torch"`) to establish baseline `tok/s`, MFU, and `B_micro` (`4` vs `8`).

### Phase 2.5 — Custom Kernel Optimization Loop (DeepSeek 4.1 Flash, Iterative)
- Profile the Phase 2 baseline step breakdown (`torch.profiler`) to confirm the biggest actual time sinks on the RTX 5070 Ti.
- Iteratively generate & plug in DeepSeek 4.1 Flash kernels in priority order (`Fused RMSNorm+Gate` -> `Fused SwiGLU / RoPE` -> `Fused Chunked CE` -> `Fused Pass-2 Hybrid Attention fwd/bwd & decode`).
- Gate every kernel through `hula/kernels/verify.py` (parity + `compute-sanitizer` + benchmark vs `torch.compile`) and verify identical 200-step loss curves on the dashboard before keeping it enabled for Stage 1 / Stage 2.

### Phase 3 — Stage 1 Foundation Base Training (~66–103 min GPU time, One-Time)
- Train 8-block 1-pass base on **1B tokens** (`7,630` steps, peak LR `3e-4`, warmup `200`, cosine to `3e-5`).
- Freeze and archive the `1B` Stage 1 checkpoint as the **reusable foundation** for Loop30 v0.1 and all future architecture ablations.
- Run baseline eval suite (including the 2D Pointer-Chasing grid) on the `1B` Stage 1 checkpoint.

### Phase 4 — Stage 2A (Loop30 Conversion) & Stage 2B (FLOP-Matched Control) (~39–60 min GPU time total)
- **Step-0 sanity check:** Load Stage 1 `1B` checkpoint into 2-pass gated model; verify val loss matches Stage 1 base before step 1.
- **Run Stage 2A (~19–30 min):** Continue for **200M tokens** (`1,526` steps, peak LR `1e-4`, warmup `50`, cosine to `1e-5`) at 2 passes; watch the 16-gate trajectories, relative residual updates, cross-pass cosine similarity, and Pass-2 local attention mass live on the dashboard.
- **Run Stage 2B (~19–30 min, Primary Control):** From the exact same Stage 1 `1B` checkpoint, continue 1-pass base for **295.4M tokens** (`2,254` steps, peak LR `1e-4`, warmup `50`, cosine to `1e-5`), overlaid against Stage 2A on the FLOP-aligned dashboard.
- *(Optional **Stage 2C**, ~13–20 min: Only if we want a rigorous token-matched 1-pass comparison, run a separate `200M`-token / `1,526`-step continuation with its own completed cosine decay to `1.00e-5`.)*

### Phase 5 — Acceptance Benchmark, Diagnostics & Report (~30 min)
- Run `eval.py` and `bench.py` on Stage 1 base, Stage 2A Loop30, and Stage 2B FLOP-matched 1-pass control (plus `torch` vs `custom` kernel latency comparisons), including:
  - Held-out loss (overall + per-domain)
  - Arithmetic & state-tracking exact match (ID + OOD) + **Flagship 2D Pointer-Chasing (`Loop30 − Baseline`) Depth × Length Heatmap**
  - **4-Way Zero-Training Gate Selectivity Ablation** (normal / Pass-2 off / calibrated mean gates / token-shuffled gates)
  - **Pass-2 Local Attention Mass vs. Context Position** (`256 -> 4,096`) and **Relative Update / Cross-Pass Cosine** summary
  - Prefill/decode latency, KV cache size, and peak VRAM
- Write a concise results report (`docs/loop30_results.md`) and prioritize high-leverage **v0.2 follow-up ablations** on the frozen Stage 1 foundation (~39–60 min each):
  - **Learned per-head Pass-2 local KV logit bias (+32 params across 4 core layers)** if Pass-2 local attention mass gets drowned out at long contexts.
  - **Static vs. dynamic gates** if calibrated mean gates match learned gates in the 4-way ablation.
  - **Higher gate LR / 3-pass recurrence / unshared norms or LoRA** if Pass 2 under-utilizes capacity.

---

## 9. Open Decisions to Confirm Before Starting Phase 0

- [ ] **English prose source (60% bucket):** Download a ~3 GB FineWeb-Edu slice onto `popos` (recommended, faithful to spec), or stay 100% offline using `proof-pile-2` (`open-web-math` + `arxiv`)?
- [ ] **Custom code corpus ([TRAINING_DATA_PLAN.md](TRAINING_DATA_PLAN.md)):** Build and include `hula_custom/code_corpus` + `holdout_native` alongside `algebraic-stack` now, or start Loop30 v0.1 with `algebraic-stack` alone and add `hula_custom` in v0.2?
- [ ] **Pass-2 attention masking across document boundaries:** Use standard EOS-separated sequence packing (fastest, simplest), or enforce strict intra-document attention masks via `BlockMask`?
- [ ] **First milestone scope:** Run a quick **100M-token pilot** (~8 min) end-to-end (base + 20M conversion + control) to validate the entire pipeline, live dashboard, and gate dynamics before launching the full 1B + 200M run? *(Strongly recommended!)*
- [ ] **Dashboard preference:** Confirm the self-hosted local web dashboard (`hula/dashboard.py` over `ssh -L 8787:127.0.0.1:8787 popos` reading `metrics.jsonl`), and whether you also want optional TensorBoard (`--tb`) or W&B mirroring.
- [ ] **Custom kernel timing:** Get the `torch.compile` baseline training end-to-end first and then drop in DeepSeek 4.1 Flash kernels in Phase 2.5 (recommended so you have an exact speedup & loss baseline), or start writing the first custom kernels (e.g. `Fused RMSNorm+Gate` / `Pass-2 Hybrid Attention`) alongside Phase 2?
