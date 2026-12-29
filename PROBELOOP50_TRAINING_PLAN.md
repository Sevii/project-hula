# ProbeLoop-50M Implementation & Training Plan — Project Hula

> **Target Spec:** [docs/probeloop50_spec.md](docs/probeloop50_spec.md) (v0.2, 22 Dec 2026)
> **Hardware:** `popos` desktop — RTX 5070 Ti (16 GB VRAM, Blackwell `sm_120`, CUDA 13.2), Ryzen 9 9950X (16C/32T), 64 GB RAM
> **Goal:** Establish Project Hula's clean multi-model layout (`shared/` + `models/<model_name>/`), implement **ProbeLoop-50M** (`50,054,400` params) as a completely separate model from **Loop30**, and run a decisive scientific evaluation against FLOP-matched ordinary recurrence, random-probe, mean-only, and response-scrambling controls.

---

## 1. Multi-Model Repository Architecture

Because Project Hula will accumulate many independent tiny architectures (`loop30`, `probeloop50`, and future experiments), **model-specific code never shares a module with another model**. Shared infrastructure lives in `shared/`, and each architecture is a self-contained package under `models/<model_name>/`:

```text
hula/
├── pyproject.toml                       # Packages: ["shared", "models", "hula"]
├── Cargo.toml
├── LOOP30_TRAINING_PLAN.md
├── PROBELOOP50_TRAINING_PLAN.md         # This plan
├── docs/
│   ├── loop30_glm_inspired_spec.md
│   └── probeloop50_spec.md
├── crates/
│   ├── hula-synth/                      # Shared synth generator (+ new edit-sensitivity tasks)
│   └── hula-pack/                       # Shared uint16 .bin shard packer (8,192 BPE)
├── shared/                              # Model-agnostic infrastructure reused across all tiny models
│   ├── __init__.py
│   ├── blocks.py                        # RMSNorm, RoPE cache, SwiGLU, GQA TransformerBlock (self + cross-attn)
│   ├── data.py                          # Memory-mapped uint16 MultiDomainDataLoader (60/30/10 stratified)
│   ├── kernels/                         # Shared op registry (rmsnorm, swiglu, rope, cross_entropy + verify.py)
│   │   ├── registry.py
│   │   ├── reference.py
│   │   ├── torch_ops.py
│   │   ├── verify.py
│   │   └── custom/
│   ├── optim.py                         # Cosine LR schedule, AdamW builder, grad-norm bucketing, atomic ckpt I/O
│   ├── telemetry.py                     # GpuMonitor + flushed JSONL TelemetryLogger (arch-tagged)
│   ├── eval_harness.py                  # Shared val-loss, greedy decode, EM scorer & 2D grid runner
│   └── dashboard.py                     # Multi-model Mission Control UI (auto-adapts panels via config["arch"])
├── models/                              # One isolated package per tiny model
│   ├── __init__.py                      # Lightweight registry: arch -> (Config, Model) for shared eval/dashboard
│   ├── loop30/                          # Loop30 (29.4M, 2-pass gated + Pass-2 local-256 KV)
│   │   ├── config.py
│   │   ├── model.py
│   │   ├── kernels/                     # Loop30-only kernels (pass2_attn, rmsnorm_gate, custom/)
│   │   ├── train.py
│   │   ├── eval.py
│   │   ├── bench.py
│   │   └── tests/
│   ├── probeloop50/                     # ProbeLoop-50M (50.05M, paired probes + signed response state)
│   │   ├── __init__.py
│   │   ├── config.py                    # ProbeLoop50ModelConfig (P(d)=109.375d^2+8210d), stage & control presets
│   │   ├── model.py                     # ProbeLoop50Transformer, ProbeController, UpdateController, ProbeLoopKVCache
│   │   ├── kernels/                     # ProbeLoop-only kernels (fused probe math, FP32 paired cross-attn, custom/)
│   │   │   ├── __init__.py
│   │   │   ├── reference.py
│   │   │   ├── torch_ops.py
│   │   │   └── custom/
│   │   ├── train.py                     # Entry: uv run python -m models.probeloop50.train
│   │   ├── eval.py                      # Entry: uv run python -m models.probeloop50.eval
│   │   ├── bench.py                     # Entry: uv run python -m models.probeloop50.bench
│   │   └── tests/
│   │       ├── test_param_count.py      # Exact 50,054,400 / 49,491,200 params + P(d) size-sweep check
│   │       ├── test_probe_math.py       # Finite-diff identity cancel, clipping, U=0 init, strict FP32 JVP parity
│   │       ├── test_causality.py        # Strict j <= t causality across all R rounds & branches
│   │       └── test_kv_cache.py         # Full-seq vs prefill+decode parity (incl. frozen C memory)
│   └── <next_tiny_model>/               # Future models drop in here cleanly
├── hula/                                # Thin backward-compatibility shims re-exporting shared/ & models/loop30/
├── scripts/                             # Shared scripts (train_tokenizer.py, fetch_prose.py, sync_to_popos.sh)
└── runs/                                # Namespaced per model on popos: runs/loop30/*, runs/probeloop50/*
```

### Migration Plan (Included in Phase 0 — Clean Full Migration)
1. Extract all model-agnostic infrastructure (`data.py`, `telemetry.py`, `RMSNorm`/`TransformerBlock`/RoPE, shared kernels `rmsnorm`/`swiglu`/`rope`/`cross_entropy`, `eval_harness.py`, `dashboard.py`) into `shared/`.
2. Migrate all Loop30-specific code (`config.py`, `model.py`, `pass2_attn`/`rmsnorm_gate` kernels, `train.py`, `eval.py`, `bench.py`, and Loop30's 4 test files) out of `hula/` into `models/loop30/`.
3. Replace `hula/` with tiny backward-compatibility re-export shims so existing scripts/checkpoints keep working while all new CLI invocations use `models.loop30.*` and `models.probeloop50.*`. **Neither `models/loop30/` nor `models/probeloop50/` imports from the other.**
4. Register `shared` and `models` in [pyproject.toml](pyproject.toml) (`packages = ["shared", "models", "hula"]` and `testpaths = ["models", "shared", "tests"]`) so `pytest`, `uv run python -m models.loop30.<cmd>`, and `uv run python -m models.probeloop50.<cmd>` all work cleanly.
5. Namespace runs as `runs/loop30/<run_name>/` and `runs/probeloop50/<run_name>/`, tagging every `config.json` with `"arch": "<model_name>"` (and keeping `shared/dashboard.py` able to read legacy flat `runs/<run_name>/` directories from existing Loop30 runs).

---

## 2. Feasibility, FLOPs & Hardware Budget (RTX 5070 Ti)

### 2.1 Exact Parameter Budget (`d = 640`)

Formula for size sweeps (`d` multiple of `128`, `d_ff = 3.5d`, `Hq = d/64`, `Hkv = d/128`, bottlenecks `d/8` and `d/4`):

$$P(d) = 109.375\,d^2 + 8210\,d \implies P(640) = 50,054,400$$

| Component | Shape / Formula | Distinct Params |
| --- | --- | ---: |
| Tied Embedding / LM Head | `8,192 × 640` | `5,242,880` |
| Attention projections (per block) | `Q, O: 640×640`; `K, V: 640×320` (`10Q / 5KV, d_head=64`) | `1,228,800` |
| SwiGLU MLP (per block) | `W_gate, W_up: 640×2,240`; `W_down: 2,240×640` | `4,300,800` |
| Block RMSNorms (per block) | `2 × 640` | `1,280` |
| **8 Distinct Blocks Subtotal** | `8 × 5,530,880` (`2 in + 4 core + 2 out`) | **`44,247,040`** |
| Memory norm (`C = RMSNorm(E)`) + Final norm | `2 × 640` | `1,280` |
| Probe controller `P` | Bias-free GELU MLP `1,280 → 80 → 640` | `153,600` |
| Update controller `U` | Bias-free GELU MLP `1,920 → 160 → 640` | `409,600` |
| **Total (ProbeLoop-50M)** | | **`50,054,400`** |

*(Warm-start Stage 1 without `P`/`U`: `49,491,200` active parameters. Note that warm-start core blocks **already use cross-attention to `C = RMSNorm(E)`**, so Loop30's Stage-1 checkpoint cannot be reused — ProbeLoop-50M trains its own reusable 1B warm-start foundation.)*

### 2.2 Exact FLOPs per Token (`T = 4,096`) & Runtime Reality Check

Because each core layer projects `(K, V)` from frozen `C` **once per forward pass** (and reuses it across all branches and rounds), per-core-evaluation matmuls only execute `Q, O, SwiGLU` (`4 × 5,120,000 = 20.48M` params/eval):

| Mode | Active Matmuls (`6N`) | Causal Attn (`6TD`/layer) | Total (`T=4096`) | Token Budget | Total PFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Stage 1: Warm-Start** (`1` core eval, BF16) | `296.9 MF/tok` | `125.8 MF/tok` (8 layers) | **`422.7 MF/tok`** | `1.0B` | **`422.7 PF`** |
| **Stage 2: ProbeLoop** (`R=2` rounds / 4 evals) | `672.3 MF/tok` | `314.6 MF/tok` (20 layers) | `986.9 MF/tok` | — | — |
| **Stage 2: ProbeLoop** (`R=3` train mean / 6 evals) | `921.4 MF/tok` | `440.4 MF/tok` (28 layers) | **`1,361.8 MF/tok`** | `200M` | **`272.4 PF`** |
| **Stage 2: ProbeLoop** (`R=4` eval / 8 evals) | `1,170.6 MF/tok` | `566.2 MF/tok` (36 layers) | `1,736.8 MF/tok` | — | — |
| **Control: Ordinary Recurrence** (`K ∈ {4,6,8}`, mean `6` evals, no `P`/`U`) | `911.3 MF/tok` | `440.4 MF/tok` (28 layers) | **`1,351.7 MF/tok`** | **`201.5M`** | **`272.4 PF`** |

> **Key FLOP-Matching Simplification:** Controller overhead (`P + U = 563.2K` params/round) is only **`0.75%`** of ProbeLoop's total FLOPs at `R=3`. Running the **Ordinary Recurrence control** with `K = 2R ∈ {4, 6, 8}` rounds (evaluated at `K = 8`) for **`201.5M` tokens** (`1,538` steps) matches ProbeLoop-50M's analytical training FLOPs almost identically (`1.0075×` ratio), and can also be calibrated against measured wall-clock FLOPs in Phase 2.

### 2.3 RTX 5070 Ti Runtime & Strict FP32 Precision Policy

The spec requires **paired core evaluations and finite-difference subtraction in FP32**. To eliminate any risk of 10-bit TF32 rounding muddying `d = (y_pos - y_neg - 2*a*u)/(2*a)` or gradients into `P`, we lock **strict IEEE FP32** (`allow_tf32=False`, `torch.amp.autocast(enabled=False)`) for the entire paired core and probe math during both pilot and full runs:

| Stage | Precision | Est. Sustained TFLOP/s | 10% Pilot | Full Run |
| --- | --- | ---: | ---: | ---: |
| **Stage 1: Warm-Start** (`1B` tok, 1 core eval) | BF16 (`allow_tf32=True`) | ~60–70 TF/s | ~11 min | ~100–115 min |
| **Stage 2A: ProbeLoop-50M** (`200M` tok, `R ∈ {2,3,4}`) | BF16 in/out + **Strict IEEE FP32 core** (`allow_tf32=False`) | ~25–35 TF/s (core) | ~13–18 min | ~130–180 min |
| **Stage 2B: Ordinary Recurrence** (`201.5M` tok, `K ∈ {4,6,8}`) | BF16 in/out + **Strict IEEE FP32 core** (matched precision) | ~25–35 TF/s (core) | ~13–18 min | ~130–180 min |

- **Precision Verification:** Phase 1 unit tests verify strict FP32 `d` against analytical directional derivatives `J_F(h) u` (`max_abs_diff < 1e-5`) and verify zero TF32 fallback inside the core context (`torch.backends.cuda.matmul.allow_tf32 = False` / `torch.set_float32_matmul_precision("highest")` scoped around the core). `bench.py` still logs TF32 vs. strict FP32 latency for reference only.
- **Pilot First:** Run a **10% pilot (`100M` warm-start + `20M` ProbeLoop + `20.15M` Ordinary Recurrence)** (~40–50 min total, with the new edit-sensitivity synth data already included) before committing to the full `1B` warm-start.

### 2.4 VRAM Budget & Activation Checkpointing (`T = 4,096`, 16 GB VRAM)

- **Static memory:** Weights (FP32 master) + grads + AdamW states (`50.05M × 16 B`) + BF16 shadow ≈ **`0.9 GiB`**.
- **Activation memory risk:** At `R = 4` rounds × `2` paired branches = **32 core-block executions in FP32**, uncheckpointed activations exceed `15.5 GiB` even at `B_micro = 1`.
- **Solution (Mandatory for Stage 2):** Wrap each probe round (or each `F(h ± a*u, C)` evaluation) in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`:
  - Saved round boundaries `[h, s]` + `C` across 4 rounds: **`~120 MiB`** at `B_micro = 1` (`~240 MiB` at `B_micro = 2`).
  - Peak recompute activations for 1 paired round: **`~4–5 GiB`** at `B_micro = 1`, **`~8–10 GiB`** at `B_micro = 2`.
  - Use `micro_batch_size = 2` (`grad_accum_steps = 16` for `batch_tokens = 131,072`) or `1` (`grad_accum_steps = 32`) based on Phase 2 VRAM profiling.
- **Inference KV Cache (`T = 4,096`, `B = 1`):**
  - 8 global KV banks (`2 in + 4 core from C + 2 out`) × `4,096 × 5 × 64 × 2`:
  - **`40.0 MiB`** in BF16, or **`60.0 MiB`** if core KV is kept in FP32 (`20 MiB` BF16 in/out + `40 MiB` FP32 core).

---

## 3. Exact Architecture & Math Contract (`models/probeloop50/model.py`)

### 3.1 Topology & Cross-Attention Memory Contract

1. **Input Blocks (2 layers, causal self-attention, BF16):**
   - Embed tokens `x = tok_emb(input_ids)` (`[B, T, 640]`).
   - Run 2 standard causal GQA blocks (`10Q / 5KV`, `d_head=64`, RoPE base `10,000`) → `E`.
2. **Frozen Core Memory:**
   - `C = mem_norm(E)` (`RMSNorm(640, eps=1e-6)`).
   - Each of the 4 core blocks projects `(K_l, V_l)` **exclusively from `C`** (applying RoPE to `K_l` at original token positions `0..T-1`), and caches `(K_l, V_l)` across **all branches and all rounds** of the forward pass.
   - During training, gradients flow freely through `K_l, V_l` back into `C` and `E`.
   - Temporary perturbed branches (`h + a*u`, `h - a*u`) **never modify `C` or cached `(K_l, V_l)`**.
3. **Core Function `F(z_in, cached_core_kv)` (4 shared cross-attention blocks, no final norm inside `F`):**
   - For each core block `l = 0..3`:
     - `q = wq(attn_norm(z))` with RoPE at original token positions `0..T-1`.
     - Causal cross-attention `SDPA(q, K_l, V_l, is_causal=True, enable_gqa=True)` — strictly `j <= t` when predicting token `t+1`.
     - `z = z + wo(attn_out)`
     - `z = z + swiglu_mlp(mlp_norm(z))`
   - Returns `z` directly (residual identity skip is intact; no final RMSNorm inside `F`).
4. **Output Blocks (2 layers, causal self-attention, BF16):**
   - Only the final committed state `h_final` enters the 2 causal output blocks → `final_norm` → tied LM head.

### 3.2 Paired Probe Round Equations (Exact Spec)

Initialize `h = E` (in FP32 inside core) and `s = zeros_like(h)` (resets per token; persists across rounds):

```python
# Per-position RMS computed independently over the feature dim (dim=-1, keepdim=True)
def feat_rms(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean(dim=-1, keepdim=True).sqrt()

# One probe round (all in FP32, autocast disabled):
v     = P(torch.cat([h, s], dim=-1))                               # [B, T, 640]
u     = v / feat_rms(v).clamp(min=1e-6)                            # unit-RMS probe direction
a     = 0.1 * feat_rms(h).clamp(min=1e-3)                          # [B, T, 1] probe scale

# Paired core evaluation (fused along batch dim [2B, T, 640], reusing cached core K, V)
h_pair = torch.cat([h + a * u, h - a * u], dim=0)
y_pos, y_neg = F_core(h_pair, core_kv).chunk(2, dim=0)

d     = (y_pos - y_neg - 2.0 * a * u) / (2.0 * a)                  # signed directional response (skip removed)
s_new = d * (5.0 / feat_rms(d).clamp(min=1e-6)).clamp(max=1.0)     # RMS clipped to <= 5.0
h_new = 0.5 * (y_pos + y_neg) + 0.1 * U(torch.cat([u, s_new, s], dim=-1))
```

### 3.3 Initialization & Weight-Decay Rules
- **Backbone (8 blocks + embeddings + norms):** Same as Loop30 (`N(0, 0.02)`, residual output projections scaled by `1 / sqrt(2 * 8) = 0.25`, RMSNorm weights `= 1.0`).
- **Probe controller `P` (`1280 → 80 → 640`, bias-free GELU):** Both layers initialized **nonzero** (`N(0, 0.02)`).
- **Update controller `U` (`1920 → 160 → 640`, bias-free GELU):** Input projection `1920 → 160` initialized nonzero (`N(0, 0.02)`); **only `U`'s output projection (`160 → 640`) initialized to exact zero**.
  - *Step-0 Warm-Start Check:* When loading the 1B warm-start checkpoint into ProbeLoop with `U_out = 0`, at `R = 1` round `h_new = 0.5*(F(h+a*u) + F(h-a*u)) = F(h) + O(a²)`, preserving the warm-start trajectory smoothly without a huge loss spike.
- **Weight decay (`0.1`):** Applied to all matrix weights (embeddings, block projections, and controller linear matrices `P` and `U`), **strictly excluded** from all RMSNorm scales (`attn_norm`, `mlp_norm`, `mem_norm`, `final_norm`).

### 3.4 Inference & Incremental Decode (`ProbeLoopKVCache`)
- **Prefill (`T > 1`):**
  1. Run 2 input blocks, populating `global_kv[0..1]`.
  2. Compute `C = mem_norm(E)`, project and store `core_kv[0..3]` in `global_kv[2..5]`.
  3. Run `R = 4` paired probe rounds (causal cross-attention over `global_kv[2..5]`), never mutating `global_kv`.
  4. Commit `h_final` into 2 output blocks, populating `global_kv[6..7]`.
- **Single-Token Decode (`T = 1` at step `t`):**
  1. Append token `t` to `global_kv[0..1]` through the 2 input blocks → `E[t]`.
  2. Compute `C[t] = mem_norm(E[t])`; project and append `(K_l[t], V_l[t])` **once** to `global_kv[2..5]`.
  3. Initialize `h = E[t]`, `s = 0` (`[B, 1, 640]`); run `R = 4` paired rounds (concatenated as `[2B, 1, 640]`), attending with `is_causal=False` over all `t+1` cached core KV entries (strictly `j <= t`).
  4. Pass committed `h_final` into 2 output blocks, appending to `global_kv[6..7]`.

### 3.5 Built-in Control & Ablation Modes

Build all required scientific controls cleanly as explicit config/forward flags on `ProbeLoop50Transformer` (no code duplication):

| Mode / Flag | Training or Eval | Exact Behavior | What It Isolates |
| --- | --- | --- | --- |
| `warmstart` | Stage 1 (1B tok) | Single core eval `h = F(E, C)`; no `P`/`U` | Shared foundation for all Stage 2 runs |
| `probe` | Stage 2 (200M tok) | Full paired probes (`R ∈ {2,3,4}` train, `R = 4` eval) | Proposed mechanism |
| `ordinary_recurrence` | Trained control (`201.5M` tok) | `h ← F(h, C)` repeated `K ∈ {4,6,8}` train (`K=8` eval); same `C`, no `P`/`U` | Value of paired probing vs. standard recurrence at matched FLOPs |
| `random_probe` | Trained control (`200M` tok) | Replace `v = P(h, s)` with i.i.d. Gaussian `v ~ N(0, I)` (same unit-RMS norm, `a`, `d`, `s`, and learned `U`) | Value of **learned** probe directions `P` vs. random directional probing |
| `mean_only` | Trained control (`200M` tok) | Run paired `h ± a*u` with `P` (or random `u`), update `h_new = 0.5*(y_pos + y_neg)` without `d`, `s`, or `U` | Value of signed response `d`/`s` & `U` vs. Gaussian/antithetic smoothing |
| `eval_override="scramble_s"` | Zero-training eval ablation | Permute `s_new` (and/or `d`) across token positions (or batch items) before feeding `U` and next round's `P` | **Crucial falsification test:** gains that survive scrambling `s` do *not* prove the response signal helped |
| `eval_override="zero_u"` | Zero-training eval ablation | Force `U(...) = 0` at inference (keeps `(y_pos+y_neg)/2`) | Isolates `U`'s contribution at test time |

---

## 4. Data Pipeline & Edit-Sensitivity Synthetic Tasks

### 4.1 Reuse Existing 8,192 BPE Tokenizer & Shards
- **Immediate reuse:** ProbeLoop-50M uses the **exact same 8,192-vocab byte-fallback BPE tokenizer and `uint16` shards** (`60%` prose / `30%` code / `10%` synth) already prepared on `popos` (`~/Projects/trainingdata/loop30_shards` — optionally symlink or rename to `shared_shards_8k`).
- **Disjoint Stage 1 / Stage 2 offsets:** Stage 1 consumes tokens `0..1B`; all Stage 2 runs (`probe` + every control) start at `data_token_offset = 1_000_000_000` so they see identical unseen tokens.

### 4.2 New Synthetic Task Family: Graph & State-Tracking With Relevant vs. Irrelevant Input Edits (`crates/hula-synth`)

The ProbeLoop-50M spec specifically calls out:
> *"include graph/state-tracking examples with relevant and irrelevant input edits."*

Add a dedicated task family to [crates/hula-synth/src/main.rs](crates/hula-synth/src/main.rs) (emitting both training examples and a dedicated held-out `edit_sensitivity.jsonl` eval suite):

1. **Counterfactual Graph Reachability / Shortest-Path With Edits:**
   - Base directed graph (8–16 nodes, 12–28 edges) + `QUERY: path(src -> dst)` + `EDIT:` adding/removing 1–2 edges.
   - Paired variants on identical base graphs:
     - **Relevant edit** (on the active path / changes reachability or target node)
     - **Irrelevant edit** (off-path distractor edge; answer unchanged)
2. **State-Machine / Variable Program With Patch Edits:**
   - 6–16 sequential register updates (`r0..r7`) + a late patch modifying either a live ancestor assignment (**relevant edit**) or a dead/overwritten variable (**irrelevant edit**) before querying final register state.
3. **Evaluation Metrics (Paired Consistency):**
   - Standard exact match on `relevant` and `irrelevant` splits separately
   - **Paired flip accuracy:** fraction of `(base, relevant_edit, irrelevant_edit)` triples where the model answers all three correctly (catches shortcuts that always flip or never flip).

---

## 5. Telemetry, Diagnostics & Multi-Model Dashboard

### 5.1 ProbeLoop-Specific Telemetry (`runs/probeloop50/<run>/metrics.jsonl`)

In addition to standard shared telemetry (loss, per-domain val loss, FLOPs, tok/s, VRAM, GPU temp/power, LR, global & group grad norms for `embed`, `in_out`, `core`, `controllers`), log ProbeLoop health metrics every `log_every` steps (computed on the final micro-batch per round `r = 1..R`):

- **Probe scale & geometry:** `rms_h`, `probe_a` (`0.1 * RMS(h)`), cosine similarity between consecutive probes `cos(u_r, u_{r-1})`.
- **Response signal health:**
  - `rms_d` (pre-clip directional response norm — flags vanishing `d -> 0` or exploding gradients early)
  - `clip_frac` (fraction of tokens hitting the `RMS(d) > 5.0` clip ceiling — if `>50%`, the core Jacobian is too stiff; if `0%` with `rms_d < 1e-3`, probes are dead)
  - `rms_s` (post-clip state norm)
  - `cancel_ratio`: `RMS(y_pos - y_neg - 2*a*u) / RMS(y_pos - y_neg)` (directly verifies whether the `2au` skip-subtraction is cleanly revealing nonlinear core curvature vs. floating-point noise!)
- **Update controller strength:**
  - `rel_u_update`: `RMS(0.1 * U(...)) / RMS(h)` per round (tracks `U` waking up from zero init)
  - `midpoint_delta`: `RMS(0.5*(y_pos + y_neg) - h) / RMS(h)`
- **Per-round compute logging:** Record the sampled `n_rounds` per step so FLOPs/token is tracked accurately on every single step (`cumulative_flops` reflects exact sampled `R`, not just an average!).

### 5.2 Multi-Model Dashboard (`shared/dashboard.py`)
- Extend the existing zero-dependency web UI to scan `runs/<model>/*` (and legacy `runs/*`) and filter/group runs by `config["arch"]`.
- Keep all shared panels universal (FLOP/token/step loss overlay, per-domain val loss, GPU/VRAM/TFLOPs, grad norms).
- Render architecture-specific hero panels dynamically:
  - `arch == "loop30"` → 16-gate openness, cross-pass cosine, Pass-2 local attention mass, 4-way gate ablation.
  - `arch == "probeloop50"` → per-round `rms_d`, `clip_frac`, `rel_u_update`, `cancel_ratio`, round-count sweep (`R = 1, 2, 4, 6`), and the **Control & Response-Scrambling Scoreboard**.

---

## 6. Custom Kernel Targets (`models/probeloop50/kernels/`)

Follow the exact same `ref` / `torch` / `custom` registry and `verify.py` gatekeeper workflow used for Loop30, targeting ProbeLoop-50M's actual bottlenecks on RTX 5070 Ti (`sm_120`):

| Priority | Kernel Target | Why It Wins |
| :---: | --- | --- |
| **1** | **Fused Probe Pre/Post Step** (`feat_rms` + normalize `u` + scale `a` + form `h±au`, and `d = (y_pos - y_neg - 2au)/(2a)` + RMS-5 clip + midpoint/update combine) | Eliminates ~12–15 separate FP32 elementwise kernel launches & HBM round-trips per round (48–60 launches at `R=4`). Clean ~120-line CUDA/Triton kernel with exact FP32 backward. |
| **2** | **Paired-Branch FP32 Cross-Attention** (`[2B, Hq, T, 64]` queries attending to shared `[B, Hkv, T, 64]` KV without physically duplicating `K, V` in HBM) | Cuts KV HBM reads in half across all `4 * R` core attention calls during both training and `R=4` decode. |
| **3** | **Shared Ops (`shared/kernels/custom/`)** | Fused `RMSNorm`, `SwiGLU`, `RoPE`, and chunked `CrossEntropy` immediately accelerate **both** Loop30 and ProbeLoop-50M (and every future model). |

---

## 7. Phased Execution Roadmap

### Phase 0 — Full Multi-Model Refactor (`shared/` + `models/loop30/` + `models/probeloop50/` skeleton) (~2–2.5 hr)
- Create `shared/` with `blocks.py` (adding `project_q` and `project_kv` helpers to `TransformerBlock`), `data.py`, `optim.py`, `telemetry.py`, `eval_harness.py`, `dashboard.py`, and shared `kernels/` (`rmsnorm`, `swiglu`, `rope`, `cross_entropy`, `verify.py`).
- Migrate Loop30 cleanly from `hula/` into `models/loop30/` (`config.py`, `model.py`, `kernels/` with `pass2_attn` + `rmsnorm_gate`, `train.py`, `eval.py`, `bench.py`, `tests/`), keeping thin compatibility shims in `hula/` (and checkpoint loader compatibility for existing Loop30 checkpoints) so nothing breaks on `popos`.
- Update [pyproject.toml](pyproject.toml), [README.md](README.md), and `scripts/sync_to_popos.sh`; verify all migrated Loop30 unit tests pass (`pytest models/loop30/tests/`).
- Create the clean `models/probeloop50/` package skeleton.

### Phase 1 — ProbeLoop-50M Core Implementation & Mandatory Unit Tests (~2.5–3 hr)
- Implement [models/probeloop50/config.py](models/probeloop50/config.py) and [models/probeloop50/model.py](models/probeloop50/model.py) (`warmstart`, `probe`, `ordinary_recurrence`, `random_probe`, `mean_only`, plus `eval_override` hooks and `ProbeLoopKVCache`).
- Pass all 4 unit test suites before touching the GPU for training:
  1. `test_param_count.py`: exact `50,054,400` params (and `49,491,200` warm-start), `P(d)` formula across `d ∈ {256, 512, 640, 768}`, weight-decay groups (norms excluded, matrices included).
  2. `test_probe_math.py`: verify `d` equals analytical directional derivative `J_F(h) u` on a linear/smooth core to `<1e-5` in FP32; verify `2au` identity skip removal; verify `RMS(s_new) <= 5.0`; verify `U_out = 0` init; verify gradient flow through **both** `y_pos`, `y_neg`, `P`, `U`, and `C`.
  3. `test_causality.py`: perturb token `t+1` and assert bit-exact (or `<1e-6`) zero change in outputs at `0..t` across `R = 4` rounds and all branches.
  4. `test_kv_cache.py`: verify `T = 128` full-sequence forward matches `prefill(64) + decode(64)` in FP32 (`max_abs_diff < 1e-4`), confirming temporary branches never mutate cached `C` KV.
- **Strict IEEE FP32 Micro-Benchmark on `popos`:** Measure exact strict-FP32 (`allow_tf32=False`) `tok/s` and peak VRAM at `B_micro ∈ {1, 2}` with per-round gradient checkpointing (`R = 2, 3, 4`), verify `d` accuracy against an analytical Jacobian-vector product (`<1e-5`), and confirm `torch.compile` compiles the single-round step cleanly without recompiling on sampled `n_rounds`.

### Phase 2 — Edit-Sensitivity Synth Generator, Shard Rebuild & Eval Harness (~1.5–2 hr)
- Implement the counterfactual **relevant vs. irrelevant input edit** generator (both graph pointer-chasing edits and variable-program patch edits) in [crates/hula-synth/src/main.rs](crates/hula-synth/src/main.rs), emitting training examples blended into the 10% `synth` bucket plus a strictly disjoint `edit_sensitivity.jsonl` eval file with paired `(base, relevant_edit, irrelevant_edit)` triples.
- Re-pack the updated `synth` domain shards via `crates/hula-pack` (reusing the existing `prose` and `code` shards untouched — takes only a couple minutes on the 9950X!) so **both the 10% pilot and the full 1B/200M runs train and evaluate on edit-sensitivity from step 0**.
- Implement `models/probeloop50/train.py`, `models/probeloop50/eval.py` (including paired triple consistency & response-scrambling), and `models/probeloop50/bench.py`, and add ProbeLoop panels to `shared/dashboard.py`.

### Phase 3 — 10% End-to-End Pilot (Strict FP32 Core + Edit-Sensitivity Data) (~45–60 min GPU time)
- Run `100M` warm-start → `20M` ProbeLoop (`R ∈ {2,3,4}`, strict FP32 core) → `20.15M` Ordinary Recurrence (`K ∈ {4,6,8}`, strict FP32 core) (+ optional `20M` Random-Probe / Mean-Only).
- Inspect live dashboard & pilot `eval.py`:
  - Does `U` wake up smoothly (`rel_u_update > 0`) without `clip_frac` saturating at `1.0`?
  - Does `cancel_ratio` stay cleanly above noise in strict FP32?
  - Does ProbeLoop beat Ordinary Recurrence on `edit_sensitivity.jsonl` paired accuracy, and does response-scrambling (`scramble_s`) degrade those gains?
- Lock final `micro_batch_size` and activation-checkpointing granularity before launching the full 1B run.

### Phase 4 — Full Spec Runs (Strict IEEE FP32 Core, Modular Checkpoints)
Treat the **1B Warm-Start** as a frozen, reusable foundation checkpoint (`runs/probeloop50/stage1_warmstart/ckpt_final.pt`), then run Stage 2 comparisons independently:
1. **Stage 1 — Warm-Start Foundation (`1B` tokens, 1 ordinary core eval, BF16):** ~1.7–1.9 hr (one-time).
2. **Stage 2A — ProbeLoop-50M (`200M` tokens, `R ∈ {2,3,4}`, strict FP32 core):** ~2.2–3.0 hr.
3. **Stage 2B — Ordinary Recurrence Control (`201.5M` tokens, `K ∈ {4,6,8}`, strict FP32 core, FLOP-matched):** ~2.2–3.0 hr.
4. **Stage 2C & 2D — Mechanistic Controls (`200M` tokens each, strict FP32 core):** `random_probe` and `mean_only` (prioritized once Stage 2A shows signal over Stage 2B / response-scrambling).

### Phase 5 — Decisive Acceptance Evaluation & Report (~30 min)
Run `models.probeloop50.eval` and `models.probeloop50.bench` across all checkpoints and write `docs/results/probeloop50_results.md`:
1. **Held-out cross-entropy loss** (overall + prose / code / synth).
2. **Exact-match accuracy:** existing 5 synth tasks (ID + OOD + 2D pointer-chasing grid) + new **relevant vs. irrelevant edit-sensitivity** paired accuracy.
3. **Round-count extrapolation sweep:** evaluate Stage 2A at `R ∈ {1, 2, 3, 4, 6, 8}` vs. Stage 2B at `K ∈ {2, 4, 6, 8, 12, 16}`.
4. **Response-scrambling & zero-`U` falsification table:** verify whether ProbeLoop's gains collapse when `s_new` is scrambled at test time.
5. **Latency & memory:** prefill (`512, 2048, 4096`), single-token decode (`256 → 4096`), persistent KV footprint (`40` / `60 MiB`), and peak VRAM.

---

## 8. Open Decisions Before Phase 0

- [x] **Migrate Loop30 now:** Included in Phase 0 — extract `shared/`, migrate Loop30 from `hula/` into `models/loop30/`, and build `models/probeloop50/` side-by-side.
- [x] **Core precision policy:** Locked to **strict IEEE FP32** (`allow_tf32=False`, `autocast(enabled=False)`) inside the paired core and finite-difference subtraction for full numerical precision.
- [x] **Edit-sensitivity data timing:** Build the counterfactual graph/state edit-sensitivity generator in `crates/hula-synth` and re-pack `synth` shards in Phase 2 **before** running the 10% pilot and full 1B/200M runs.
- [ ] **Control order:** Run Stage 2A (`probe`) + Stage 2B (`ordinary_recurrence`) first and only spend GPU time on `random_probe` and `mean_only` if Stage 2A beats Stage 2B (or shows signal on response-scrambling)?
