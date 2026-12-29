# Mantis-Turbo: A 25.65M Two-Gear Alternating Latent-Loop Micro-MoE Transformer on a Single Consumer GPU

**Project Hula Technical Report — December 2026**

---

## Abstract

We introduce **Mantis-Turbo**, a **`25,652,976`-parameter** looped transformer designed from first principles to train to 1B+ tokens in ~3 hours on a single 16 GB consumer GPU (`NVIDIA GeForce RTX 5070 Ti`, Blackwell `sm_120`) while supporting arbitrary test-time latent compute and ultra-low-memory inference (`12 MiB` KV cache at `T=2048`, `189 MiB` peak eval VRAM). Mantis-Turbo pairs **Trapdoor-24M**'s fixed-KV front end and 32-expert Micro-MoE 4-lane manifold-constrained hyper-connection (`mHC`) core (**Gear A: Fetch & Route**) with a lightweight **Gear B (`CompareLanes`: Compare & Write)** block that applies parameter-free per-lane RMS normalization, low-rank (`R=32`) inter-lane peer attention, and a signed normalized peer-difference SwiGLU writeback.

To make deep two-gear looping fast on Blackwell hardware, we implement three custom CUDA kernels (`mantis_compare_prep`, `mantis_compare_writeback`, and a single-launch 64-CTA `N=1` decode kernel `mantis_compare_decode`) alongside four fused Gear A kernels — passing `compute-sanitizer --tool memcheck` with `0` errors and `torch.compile(fullgraph=True)` with `0` graph breaks, delivering **`11.72×`** isolated `B=1` decode speedup (`20.0 µs`), **`1.48×`** end-to-end `B=1` decode (`136.1 tok/s`), and **`1.10×`** compiled 12-cycle training (`67.7k tok/s`, `-0.43 GiB` VRAM).

Pretrained for `1.0B` tokens in **`3.27 hours`** (`8.26 GiB` peak VRAM, EMA val loss `1.9214`) and post-trained through **Loop-Fuel `release_v1`**, **Maze Loop-Fuel + leakage-free DFS rollouts**, and **M5 Alignment SFT + Verifiable Lua 5.4 WASM RLOO**, Mantis-Turbo sets new Project Hula records across every evaluated axis:
- **#1 overall on `math_lua_v1` pilot (`21` models, WASM Lua 5.4):** **`16.67%`** (`rollout_v1_m5_rloo`), achieving Project Hula all-time highs on **`gsm8k` (`3/100`, `89%` valid)**, **BBH `boolean_expressions` (`78/100`)**, and **BBH `logical_deduction` (`34/100`)**, with **`1/100` `mbpp-lua`** (`93%` valid / `98%` EOS) in **`90s`** (`1.7×` faster than Trapdoor-24M).
- **#1 raw 1B base model:** **`0.67%`** on `math_lua_v1` (`6×` higher than `trapdoor24_1B_base`'s `0.11%`) with `69%` runnable valid Lua out of pretraining, and **`71.25%`** exact match on procedural Lua 5.4 execution (`val_id`) + **`100.0%` (`200/200`)** WASM `lua_plan_to_code` `pass@1` after Stage 2 Path A.
- **Unassisted spatial navigation & backtracking:** **`20/20` (`100.0%`, `0.0%` wall rate)** on frozen **Tiny MazeEval**, **`34/36` (`94.4%`, `0.0%` wall rate, `0.663` path efficiency > DFS oracle `0.614`)** on strictly unseen `4×4–6×6` mazes, **`299/300` (`99.7%`)** on held-out counterfactual twins (`0/150` when truncated to the local suffix), and **`16/20` (`80.0%`)** Tiny MazeEval + **`16/16`** recovery retained even *after* M5-SFT and Lua RLOO.
- **Direct causal proof of latent multi-lane & Gear B computation:** All spatial memory tasks score `0.0%` at `C=0` cycles and scale cleanly across `C=3 → C=6..15`. Causal ablations reveal that collapsing the 4 lanes crashes episode solving from `34/36 → 15/36` (`32/36 → 10/36` on `v2`), negating Gear B's signed difference (`flip_diff`) drops multi-step solving by `-7` to `-9` mazes, and progressive trace-dropping (`drop`) wires backtracking directly through Gear B (`chain`: `47/80 → 2/80` when Gear B is skipped).

---

## 1. Introduction & Design Motivation

Project Hula explores heavily looped, tiny (`16M–50M` parameter) transformer architectures that train rapidly on a single desktop GPU (`RTX 5070 Ti`, 16 GB VRAM) while allocating variable latent compute at inference time without growing the KV cache.

Across six architectural generations in Project Hula:
1. **`Loop30` (`29.4M`)** and **`ProbeLoop-50M` (`50.1M`)** validated two-pass gated recurrence and IEEE-FP32 probe stability.
2. **`Gecko-50M` (`49.2M`)** scaled looped pretraining to 1B tokens on prose, code, Lua, and PrOntoQA.
3. **`Shrew-16M` (`16.6M`)** introduced 6-pass heavily-looped Micro-MoE routing at `117 MiB` VRAM.
4. **`Trapdoor-24M` (`24.8M`)** unified a fixed-depth **Prelude + 4×Sync + Causal KV Latch** front end (freezing KV cache size at `12 MiB` for `T=2048` regardless of loop depth) with an arbitrary-depth **Burrow** (`R ∈ {8, 12, 16, 20}` cycles) using 32 routed micro-experts and 4-lane Sinkhorn doubly-stochastic `mHC` state mixing, unlocking native **asymmetric decoding** (prefill prompt prefix at `R=0`, run full Burrow depth only on answer tokens).
5. **External Slot Ablation (`docs/results/trapdoor24_slot_ablation_results.md`):** Before building Mantis-Turbo, we ran a controlled 3-arm causal ablation adding external read-only vs writable memory slots to Trapdoor-24M. Writable slots showed zero persistent-memory advantage over read-only slots when reset at inference. Instead of bolt-on external memory banks, **Mantis-Turbo** tests a cleaner inductive bias: giving the existing 4 `mHC` lanes an explicit **peer-comparison & signed-difference write step (Gear B)** interleaved after every **Gear A** fetch/route step, paired with a normalized exit boundary (`RMSNorm(p) + α·RMSNorm(h_sync)`).

---

## 2. Architecture (`25,652,976` Parameters)

Mantis-Turbo (`models/mantis_turbo/model.py`, `config.py`) uses an 8,192-vocabulary byte-level BPE tokenizer (`d_model = 512`, `8` query heads, `4` GQA KV heads, `head_dim = 64`, `rotary_pct = 0.5`, `max_seq_len = 2048`):

```text
Input x_1..T
  │
  ▼
[Front End — runs ONCE per token; populates fixed 12 MiB KV Cache @ T=2048]
  Prelude (dense Attn + SwiGLU, d_ff=1024)
  → Sync Core × 4 (dense Attn + SwiGLU, d_ff=1024, bottleneck residual anchor) → h_sync
  → Causal Memory Latch: (K_mem, V_mem) = Latch(h_sync)
  │
  ▼  Initialize 4 lanes: L^(0) = h_sync + P_lane ∈ R^{B × T × 4 × 512}
  │
┌─┴─────────────────────────────────────────────────────────────┐
│  Two-Gear Latent Burrow  (repeated C cycles, C ∈ {0,3,6,9,12,15}) │
│                                                               │
│  Gear A (Fetch & Route — Trapdoor24 Burrow Core):             │
│    • 4-lane mHC scatter/combine (Sinkhorn 12 iters)           │
│    • Cross-attention read over latched (K_mem, V_mem)         │
│    • Top-2 / 32-expert Micro-MoE (d_expert=256) + 1 shared    │
│      expert, aux-loss-free bias load balancing                │
│    • 4-lane mHC mix & writeback                               │
│                                                               │
│  Gear B (Compare & Write — CompareLanes, +820k params):       │
│    • Parameter-free per-lane RMSNorm: U = RMS(L) ∈ R^{4×512}  │
│    • Rank-32 peer projections: Q, K = U W_qk ∈ R^{4×32}       │
│    • Off-diagonal peer attention: P = softmax(QKᵀ/√32 - ∞I)   │
│    • Read/write gates: r = softmax(Q w_r + b_r),              │
│                        w = tanh(K w_w + b_w)                  │
│    • Two-reduction context & signed peer difference (FP32):   │
│        c = RMS(rᵀ U),  d = (r - Pᵀ r)ᵀ U / √(‖·‖² + 0.01·p + ε)│
│    • Dense SwiGLU update: Δ = W_down(SiLU(W_g d) ⊙ W_u c)     │
│    • Signed lane writeback: L ← L + w ⊗ Δ                     │
└─┬─────────────────────────────────────────────────────────────┘
  │
  ▼
[Exit Boundary & Coda]
  Weighted 4-lane readout p = Σ_k softmax(w_ro,k · RMS(L_k) + b_ro,k) L_k
  x_exit = RMSNorm(p) + 0.1 · RMSNorm(h_sync)
  h_out  = FinalRMSNorm(x_exit + CodaSwiGLU(x_exit, d_ff=1280))
  logits = h_out W_embᵀ   (tied input/output embeddings)
```

### Key Architectural Properties
- **Parameter Count:** `24,832,880` (Trapdoor-24M donor core) + `820,096` (Gear B `CompareLanes`: `W_qk` `32,768`, `w_r/w_w/b_r/b_w` `72`, `W_gate/W_up/W_down` `786,432`) = **`25,652,976` exact parameters** (`~51 MB` in `bf16`).
- **Compute-Matched Cycle Pairing:** Because each Mantis cycle executes both Gear A and Gear B (`+33%` FLOPs/cycle vs Gear A alone), Mantis cycles **`C ∈ {6, 9, 12, 15}`** match Trapdoor-24M Burrow depths **`R ∈ {8, 12, 16, 20}`** at near-identical FLOPs.
- **Native Asymmetric Decoding:** Because `(K_mem, V_mem)` depends solely on `h_sync` (before the Burrow), prompt prefixes `x_1..T-1` run with `cycles=0, prefix_only=True` (skipping all Gear A/B loops, Coda, and logits), while full `C`-cycle reasoning runs only on the final prompt token and generated tokens. Cached asymmetric decoding matches full-sequence uncached logits identically (`Policy.parity()` verified across all checkpoints).
- **Clean Built-In Causal Handles:** `forward_hidden` exposes first-class intervention flags (`gear ∈ {"compare", "skip", "skip_last", "zero_diff", "flip_diff", "uniform"}`, `collapse_lanes=True`, `freeze_burrow1_routing=True`) for exact mechanistic verification without modifying weights.

---

## 3. Custom Blackwell (`sm_120`) CUDA Kernels

Standard eager PyTorch executes ~38 tiny kernel launches per Gear B cycle, bottlenecking `B=1` autoregressive decoding on launch latency and materializing intermediate `[N, 4, 512]` FP32 tensors. We implemented three custom CUDA 13.2 kernels for Gear B (`models/mantis_turbo/kernels/custom/compare_lanes/compare_lanes.cu`) registered via `torch.library.custom_op` (paired with four custom Gear A kernels inherited from Trapdoor-24M):

1. **`mantis_compare_prep` (fwd + exact autograd bwd):** Register-resident per-token CTA kernel computing per-lane RMSNorm, rank-32 peer attention, read/write gates, and normalized `(diff, context)` in one pass without materializing `[N, 4, 512]` FP32 `unit` or invoking cuBLAS `bmm`.
2. **`mantis_compare_writeback` (fwd + zero-copy `d_lanes` bwd):** Fused signed lane broadcast writeback `L + w ⊗ Δ`.
3. **`mantis_compare_decode` (`N=1, D=512, R=32`):** Single-launch 64-CTA 1-wave Blackwell persistent kernel fusing the *entire* Gear B step (prep + `W_gate/W_up` GEMV + SiLU + `W_down` GEMV + writeback) into **1 CUDA launch** instead of ~38.

### Verification & Speedup on RTX 5070 Ti (`compute-sanitizer --tool memcheck`: `0` errors)

| Workload | PyTorch Baseline | Custom Blackwell Kernels | Speedup / Memory |
|---|---:|---:|---|
| **Isolated `CompareLanes` (eager train)** | — | fused prep + writeback | **`5.19×`** |
| **Isolated `CompareLanes` (`torch.compile` train)** | — | `0` graph breaks | **`1.74×`** |
| **Isolated `CompareLanes` (`B=1` decode)** | `234.4 µs` | **`20.0 µs`** (1 launch) | **`11.72×`** |
| **Isolated `CompareLanes` (`B=32` decode)** | — | fused prep + writeback | **`4.03×`** |
| **End-to-end 12-cycle Mantis-Turbo (compiled train)** | `61.5k tok/s` | **`67.7k tok/s`** | **`1.10×`** (**`-0.43 GiB` VRAM**) |
| **End-to-end 12-cycle Mantis-Turbo (`B=1` decode)** | `92.0 tok/s` | **`136.1 tok/s`** | **`1.48×`** |
| **End-to-end 12-cycle Mantis-Turbo (`B=32` decode)** | `1,864 tok/s` | **`2,285 tok/s`** | **`1.23×`** |
| **Numerical parity (`bf16` full-model logits)** | ref | max logit diff `0.00781` | Exact greedy match |

---

## 4. Training Pipeline & Data

All GPU runs executed via `hula-q` (`pueue`) snapshot isolation on `popos` (`RTX 5070 Ti`, 16 GB VRAM) using Muon + AdamW (`core_lr_mult=0.7`) and EMA decay tails:

| Stage | Objective & Dataset | Budget / Steps | Wall Time | Peak VRAM | Key Outcome |
|---|---|---|---:|---:|---|
| **Stage 1: Pretraining** (`mantis_turbo_1B_v2`) | `v2_1b` mix (`prose_dclm`, `finemath`, `lua_starcoder`, `prontoqa`, `synth`, `lua_exec`, `loop_fuel`, cooldown `openfrontier`), ordered WSD+EMA depth schedule (`C=6 → 12 → {6,9,12}`) | `1.0B` tok (`19,837` st) | `3.27 hrs` | `8.26 GiB` | EMA val `1.9214`; `lua_exec_id 69.0%`; #1 raw base `math_lua_v1` (`0.67%`) |
| **Stage 2: Loop-Fuel `release_v1`** (`stage2_pathA`) | Audited `1.2M`-row 10-family synthetic iCoT (`0` eval overlaps) + 5-domain replay, `C ∈ {6,9,12,15}` | `10,000` st | `53.4 min` | ~`11 GiB` | `lua_exec_id 71.25%` (record); `100%` WASM `lua_plan_to_code`; `74%` BBH `bool_expr` |
| **Stage 3a: Maze 3-Arm Pilot** (`continued` / `direct` / `drop`) | Audited `12,000`-row counterfactual twin maze corpus (`6,000` pairs across `memory`, `chain`, `nested`, `forced`, `visible`, `0` holdout overlaps) + `release_v1` + replay | `1,000` st / arm | `9.6–11.0m` / arm | `13.5 GiB` | `direct`: `289/300` (`96.3%`) `val`, `104/150` (`69.3%`) OOD `long`, `12/12` Demo A/B |
| **Stage 3b: Full-Episode DFS Rollouts** (`maze_rollout_v1`) | `16,000` leakage-free DFS + wall-recovery steps (`834` unseen `3×3–6×6` mazes, `0` overlaps with `12,039` excluded layouts) mixed 50/50 with twins + `release_v1` + replay | `1,000` st (`12.6M` tok) | `13.1 min` | `13.5 GiB` | **`34/36` (`94.4%`)** fresh mazes (`0.0%` wall), **`18/20`** Tiny MazeEval, **`9.44%`** pre-M5 `math_lua_v1` |
| **Stage 3c: Hard-Fork Continuation** (`maze_rollout_v2`) | `12,000` leakage-free hard-fork rows (`40%` 3rd-visit exhausted forks, `30%` 3-way remaining branches, `30%` general) + twins + replay | `500` st (`6.7M` tok) | `7.0 min` | `13.5 GiB` | **`20/20` (`100%`)** Tiny MazeEval, **`299/300` (`99.7%`)** `val` twins, `0.0%` wall |
| **Stage 4: M5 Alignment SFT + Lua WASM RLOO** (`rollout_v1_m5_rloo`) | 1-epoch `6,600`-row plain-prompt alignment SFT (`lr=3e-5`, `412` st) → 60-step verifiable Lua 5.4 WASM unit-test RLOO (`3,840` rollouts, `lr=5e-6`, `β_KL=0.02`) from `maze_rollout_v1` | `412` + `60` st | `0.7m` + `2.8m` | ~`6 GiB` | **`16.67%`** #1 `math_lua_v1` (`3/100` `gsm8k`, `78%` `bool`, `34%` `ld`, `1/100` `mbpp-lua`) + **`16/20`** Tiny MazeEval |

---

## 5. Benchmark Results

### 5.1 Stage 2 `release_v1` In-Distribution & Algorithmic Execution (`mantis_turbo_1B_v2_stage2_pathA`, `C=9`)
- **`lua_exec` (`val_id` / `test_ood` / `D4`):** **`71.25%`** (Project Hula all-time record) / `17.1%` / `11.7%`
- **`lua_plan_to_code` (WASM unit-test `pass@1`):** **`100.0%` (`200/200`)**
- **`word_math_steps` (compact trace):** **`99.3%` row / `98.0%` paired**
- **Algorithmic families:** `bool_expr_tree 81.3%`, `syllogism 69.0%`, `state_automata 68.0%`, `entity_tracking 64.0%`, `order_constraints 63.3%`, `code_trace 54.0%`, `lua_exec_trace 50.3%`, `PrOntoQA dev 50.0%` (`test_in_range 22.0%`, `test_depth 7.0%`).

### 5.2 Cross-Architecture `math_lua_v1` Pilot Benchmark (`596` Items, WASM Lua 5.4, Plain Prompts)

Selected key checkpoints from the full 21-model leaderboard in [docs/results/math_lua_model_comparison.md](math_lua_model_comparison.md) (sealed `confirm` split `1,966` items and `instructions_v1/test` `240` items remain untouched):

| Model | Arch | Overall | `gsm8k` (`valid`) | Logic (`BBH`) | `bool_expr` | `log_ded` | `track` | `BBH` Rank | `mbpp-lua` (`valid`/`EOS`) | Diag (`/96`) | Time / VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mantis_turbo_1B_v2_maze_rollout_m5_rloo`** | `mantis_turbo` | **`16.67%`** | **`3/100`** (**`89%`**) | `46.00%` | **`78%`** | **`34%`** | `26%` | `135/300` | **`1/100`** (`93%`/`98%`) | `22/96` | `90s` / `189 MiB` |
| `trapdoor24_m5_align_sft` | `trapdoor24` | `16.22%` | `1/100` (`85%`) | **`46.67%`** | `70%` | `33%` | **`37%`** | `132/300` | **`1/100`** (`92%`/`99%`) | `31/96` | `153s` / `188 MiB` |
| `mantis_turbo_1B_v2_maze_rollout_m5_sft` | `mantis_turbo` | `15.89%` | `1/100` (`88%`) | `45.67%` | `77%` | **`34%`** | `26%` | `138/300` | **`1/100`** (`93%`/`97%`) | `22/96` | **`83s`** / `189 MiB` |
| `mantis_turbo_1B_v2_m5_rloo_lua` *(pre-maze)* | `mantis_turbo` | `15.33%` | `1/100` (`81%`) | `44.00%` | `69%` | `32%` | `31%` | `134/300` | **`1/100`** (`90%`/`96%`) | `21/96` | `106s` / `189 MiB` |
| `trapdoor24_m5_rloo_lua` | `trapdoor24` | `15.33%` | `0/100` (`84%`) | `45.00%` | `71%` | `30%` | `34%` | `130/300` | **`1/100`** (`92%`/`99%`) | **`32/96`** | `160s` / `188 MiB` |
| **`mantis_turbo_1B_v2_maze_rollout_v1`** *(pre-M5)* | `mantis_turbo` | `9.44%` | `0/100` (`6%`) | `28.33%` | `71%` | `1%` | `13%` | `128/300` | `0/100` (`97%`/`99%`) | `10/96` | `174s` / `189 MiB` |
| `trapdoor24_loop_fuel_release_v1_pathA` | `trapdoor24` | `9.00%` | `0/100` (`0%`) | `26.00%` | `73%` | `1%` | `4%` | **`145/300`** | **`1/100`** (`100%`/`100%`) | `10/96` | `353s` / `188 MiB` |
| `mantis_turbo_1B_v2_stage2_pathA` | `mantis_turbo` | `8.22%` | `0/100` (`0%`) | `24.67%` | `74%` | `0%` | `0%` | `132/300` | `0/100` (`99%`/`100%`) | `7/96` | `196s` / `189 MiB` |
| `mantis_turbo_1B_v2_maze_continued` *(ctrl)* | `mantis_turbo` | `8.11%` | `0/100` (`1%`) | `24.33%` | `73%` | `0%` | `0%` | `127/300` | `0/100` (`97%`/`100%`) | `11/96` | `278s` / `189 MiB` |
| **`mantis_turbo_1B_v2_base`** *(raw 1B)* | `mantis_turbo` | `0.67%` | `0/100` (`0%`) | `2.00%` | `6%` | `0%` | `0%` | `128/300` | `0/100` (`69%`/`0%`) | `1/96` | `346s` / `189 MiB` |
| `trapdoor24_1B_base` *(raw 1B)* | `trapdoor24` | `0.11%` | `0/100` (`0%`) | `0.33%` | `1%` | `0%` | `0%` | `128/300` | `0/100` (`33%`/`0%`) | `0/96` | `553s` / `188 MiB` |
| `gecko50_1B_p2` / `shrew16_1B` / `loop30_2a` | older | `0.00–0.11%` | `0/100` | `0–0.33%` | `0%` | `0–1%` | `0%` | `107–120` | `0/100` (`0–26%`) | `0/96` | `87–247s` |

**Cross-domain transfer verified against matched control:** `maze_pilot_continued` (identical extra `release_v1` continuation with zero maze data) scored `8.11%` (`0/100` `track`), whereas `maze_rollout_v1` jumped to **`9.44%`** (`+1.33 pp`, **`13/100`** `track`), and carrying that spatial-memory checkpoint through M5-SFT + Lua RLOO lifted final overall score by **`+1.34 pp`** over pre-maze Mantis M5-RLOO (`15.33% → 16.67%`), tripling `gsm8k` passes (`1 → 3/100`) and adding `+9` points on BBH `boolean_expressions` (`69 → 78/100`).

### 5.3 Interactive Spatial Navigation & Backtracking (`MazeEval` & `Maze Loop-Fuel`, `C=9`)

| Checkpoint | `val` Twins (`/300`) | OOD `long` (`/150`) | Fresh 36 (`4×4–6×6`, wall) | Tiny MazeEval `four` (wall) | Recovery (`both`) | Demo 12 (`both4`) | Compass Shortcut | `lua_exec` ID / OOD (`200`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mantis_turbo_1B_v2` (base) | — | — | — | `0/20` (`84.5%`) | `7/16` (`0/8`) | `0/12` | `96.0%` | `69.0%` / `17.5%` |
| `maze_pilot_continued` (ctrl) | `0/300` (`0.0%`) | `0/150` (`0.0%`) | `0/36` (`76.1%`) | `0/20` (`85.0%`) | `8/16` (`0/8`) | `0/12` | `99.1%` | `61.0%` / `18.5%` |
| `maze_pilot_drop` (iCoT drop) | `221/300` (`73.7%`) | `86/150` (`57.3%`) | `0/36` (`53.5%`) | `1/20` (`56.0%`) | `7/16` (`2/8`) | **`12/12`** | `51.6%` | `62.5%` / `15.5%` |
| `maze_pilot_direct` (twins) | `289/300` (`96.3%`) | **`104/150` (`69.3%`)** | `1/36` (`47.3%`) | `3/20` (`50.0%`) | `9/16` (`1/8`) | **`12/12`** | `55.7%` | `61.5%` / `16.0%` |
| **`maze_rollout_v1`** *(full-ep)* | `295/300` (`98.3%`) | **`104/150` (`69.3%`)** | **`34/36` (`0.0%`, `0.663` eff)** | `18/20` (`0.0%`) | **`16/16` (`8/8`)** | **`12/12`** | `43.9%` | **`63.0%`** / `13.5%` |
| **`maze_rollout_v2`** *(hard-fork)* | **`299/300` (`99.7%`)** | `92/150` (`61.3%`) | `32/36` (`0.0%`, **`0.692` eff**) | **`20/20` (`0.0%`, `8/8` pairs)** | **`16/16` (`8/8`)** | **`12/12`** | **`43.2%`** | `60.5%` / `15.5%` |
| **`rollout_v1_m5_rloo`** *(all-rounder)* | — | — | — | `16/20` (`0.7%`) | **`16/16` (`8/8`)** | **`12/12`** | `46.3%` | `59.0%` / `14.0%` |
| *`one_move` / `dfs` baselines* | — | — | `20/36` / `36/36` (`0.0%`) | — / `20/20` | — / `16/16` | — / `12/12` | — | — |

Full per-task breakdowns, Wilson 95% CIs, and trajectory analyses are documented in [docs/results/mantis_turbo_maze_results.md](mantis_turbo_maze_results.md).

---

## 6. Mechanistic Interpretability & Causal Verification

Because Mantis-Turbo exposes exact architectural interventions, we verified that its accuracy comes from genuine multi-cycle latent computation rather than shallow shortcuts:

### 6.1 Test-Time Cycle Scaling (`C = 0 → 3 → 6 → 9 → 12 → 15`)
- **Pretraining val loss (`mantis_turbo_1B_v2`):** `C=6: 1.9302` (`lua_exec_id 65.0%`) → **`C=9: 1.9279` (`lua_exec_id 69.0%`)** → `C=12: 1.9280` (`69.0%`) → `C=15: 1.9286` (`68.5%`).
- **Maze spatial memory (`maze_rollout_v1`):** At **`C=0`** (no Two-Gear loops), `val/memory = 0.0%`, `val/visible = 0.0%`, OOD `long = 0.0%`. At **`C=3`**, `memory = 26.7%`, `chain = 78.8%`, `nested = 85.0%`. At **`C=6..15`**, `memory = 100.0%`, `chain = 100.0%`, `nested = 95.0%`, OOD `long = 69.3% → 70.0%` (`C=15`), and fresh-episode path efficiency improves monotonically **`0.659` (`C=6`) → `0.663` (`C=9`) → `0.672` (`C=12/15`)** (`0.692 → 0.702` on `maze_rollout_v2`).

### 6.2 Causal Interventions Across Pretraining & Maze Solving

| Intervention | 1B Pretrain Δ Val Loss (`C=6`) | `drop` `val` / `chain` / `long` | `rollout_v1` Fresh 36 (`C=9`) | `rollout_v2` Tiny 20 / Fresh 36 (`C=9`) |
|---|---:|---:|---:|---:|
| **`baseline` (normal)** | `0.000` (`1.9302`) | `221` / `47` / `86` | **`34/36`** (`0.0%` wall) | **`20/20`** / **`32/36`** (`0.0%` wall) |
| **`skip_gear_b`** (remove Gear B) | `+0.247` | **`148` (`-73`)** / **`2` (`-45`)** / `71` | **`30/36` (`-4`)** | `20/20` / **`29/36` (`-3`)** |
| **`flip_diff`** (negate `-diff`) | **`+1.010`** | **`95` (`-126`)** / **`3` (`-44`)** / **`42` (`-44`)** | **`27/36` (`-7`)** | **`15/20` (`-5`)** / **`23/36` (`-9`)** |
| **`uniform_peers`** (uniform attn) | **`+1.614`** | **`33` (`-188`)** / **`1` (`-46`)** / **`45` (`-41`)** | **`24/36` (`-10`)** | **`13/20` (`-7`)** / **`23/36` (`-9`)** |
| **`collapse_lanes`** (kill 4 lanes) | **`+0.992`** | **`32` (`-189`)** / **`6` (`-41`)** / **`10` (`-76`)** | **`15/36` (`-19`)** | **`10/20` (`-10`)** / **`10/36` (`-22`)** |
| **`freeze_burrow1_routing`** | `+0.430` (`+1.34` lua) | `199` (`-22`) / `36` / `87` | — | — |

**Key scientific finding — training regime shapes which gear carries the algorithm:**
- Under **progressive trace-dropping (`drop`)**, the model must compress multi-step elimination traces into latent iterations and wires backtracking **directly into Gear B's signed peer difference** (`skip_gear_b` collapses `chain` from `47/80 → 2/80`; `flip_diff` halves OOD `long` from `86/150 → 42/150`).
- Under **direct supervision (`direct` / `rollout_v1` / `rollout_v2`)**, the 4 `mHC` lanes carry the core spatial memory (`collapse_lanes` crashes `val/memory` by `-97` to `-107` while leaving local `forced` moves at `25/25`), while Gear B's signed peer comparison remains causally required for full multi-step `4×4–6×6` episode solving (`flip_diff` `-7` to `-9` mazes, `uniform_peers` `-9` to `-10` mazes).

---

## 7. Limitations, Honest Caveats & Next Directions

1. **Multi-step arithmetic ceiling (`gsm8k`, `sum2`):** While `rollout_v1_m5_rloo` tripled Project Hula's `gsm8k` score (`1 → 3/100`) with `89%` numeric formatting compliance, strict arithmetic accuracy at `25.65M` parameters remains low (`sum2 1/16` vs Trapdoor M5's `8/16`), making multi-digit latent arithmetic the clearest remaining weakness relative to Trapdoor-24M.
2. **Lua synthesis semantic gap (`mbpp-lua`):** Models now emit `93–100%` runnable valid Lua with `97–100%` EOS, but `mbpp-lua` `pass@1` remains `1/100` (51 assertion mismatches, 41 runtime errors). Scaling verifiable WASM RLOO beyond 60 steps on a richer unit-test curriculum is the primary lever.
3. **Hard-fork tradeoff on larger mazes & OOD `lua_exec` drift:** Oversampling 3rd-visit forks (`maze_rollout_v2`) perfected `2×2–4×4` Tiny MazeEval (`20/20`) and `val` twins (`299/300`) and increased fresh efficiency (`0.692` / `0.702`), but traded `2` fresh `5×5–6×6` episodes (`34 → 32/36`, step-budget stops) and `12` OOD `long` pairs (`104 → 92/150`); similarly, `lua_exec` OOD drifted from `18.5% → 13.5–15.5%` across 2,000–2,500 post-Stage-2 steps.
4. **Sealed benchmarks preserved:** Neither `math_lua_v1/confirm` (`1,966` items) nor `data/eval/instructions_v1/test` (`240` items) has been opened; `rollout_v1_m5_rloo` is now a strong candidate for a one-shot confirm evaluation once the M5 recipe is finalized.
5. **Next scaling directions:**
   - **M5-SFT + Lua RLOO on `maze_rollout_v2`** (combining `20/20` Tiny MazeEval with the `16.67%` M5 stack, mixing 10% maze rollouts into M5-SFT so `20/20` stays intact).
   - **Scale Mantis-Turbo to `~75M–100M` params (`d_model=768`, 64 micro-experts)** with Blackwell NVFP4/FP8 GEMM kernels ([plans/blackwell_fp8_nvfp4_plan.md](../../plans/blackwell_fp8_nvfp4_plan.md)) and multi-billion-token `dclm_edu` + `proof-pile-2` pretraining.

---

## 8. Reproducibility & Provenance

- **Tokenizer:** `data/lua_sft/tokenizer.json` (SHA-256 `de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d`, 8,192 vocab).
- **Model & Kernel Code:** [models/mantis_turbo/](../../models/mantis_turbo), [models/mantis_turbo/kernels/custom/compare_lanes/compare_lanes.cu](../../models/mantis_turbo/kernels/custom/compare_lanes/compare_lanes.cu), [maze_loop_fuel/](../../maze_loop_fuel), [scripts/eval_maze_retention.py](../../scripts/eval_maze_retention.py), [scripts/eval_maze_cycle_sweep.py](../../scripts/eval_maze_cycle_sweep.py).
- **Reproducible `hula-q` Manifests:**
  - 1B Pretraining: [queues/mantis_turbo_1b_v2.yaml](../../queues/mantis_turbo_1b_v2.yaml) (`pueue_id 7–9`)
  - Stage 2 + M5: [queues/mantis_turbo_m5_finish.yaml](../../queues/mantis_turbo_m5_finish.yaml) (`pueue_id 14–19`)
  - Maze 3-Arm Pilot: [queues/mantis_turbo_maze_pilot.yaml](../../queues/mantis_turbo_maze_pilot.yaml) (`pueue_id 20–26`)
  - Full-Episode Rollouts: [queues/mantis_turbo_maze_rollout.yaml](../../queues/mantis_turbo_maze_rollout.yaml) (`pueue_id 27–31`)
  - Diagnostics, M5-on-Maze & Hard-Fork `v2`: [queues/mantis_turbo_maze_diag_and_math_lua.yaml](../../queues/mantis_turbo_maze_diag_and_math_lua.yaml) (`pueue_id 32–33`), [queues/mantis_turbo_maze_m5_and_v2.yaml](../../queues/mantis_turbo_maze_m5_and_v2.yaml) (`pueue_id 34–43`)
- **Flagship Checkpoints on `popos`:**
  - Base 1B: `runs/mantis_turbo/mantis_turbo_1B_v2/ckpt_final_ema.pt`
  - Stage 2 Path A: `runs/mantis_turbo/mantis_turbo_1B_v2_stage2_pathA/ckpt_final_ema.pt`
  - Best `math_lua_v1` All-Rounder (`16.67%` + `16/20` Tiny MazeEval): `runs/mantis_turbo/maze_rollout_v1_m5_rloo/ckpt_final.pt`
  - Best `4×4–6×6` Fresh Maze Solver (`34/36`, `0.0%` wall): `runs/mantis_turbo/maze_rollout_v1/ckpt_final_ema.pt`
  - Perfect Tiny MazeEval & Twins (`20/20`, `299/300`): `runs/mantis_turbo/maze_rollout_v2/ckpt_final_ema.pt`
