# Mantis-Turbo (`mantis_turbo`)

<p align="center">
  <img src="assets/mantis_turbo.jpg" alt="Mantis-Turbo Mascot" width="640" />
</p>

> **The short version:** Mantis-Turbo is a **25.65M-parameter** flagship looped transformer that upgrades Trapdoor-24M's 4-lane Burrow into an alternating **Two-Gear loop** — **Gear A (Fetch & Route)** paired with **Gear B (`CompareLanes`: Compare & Write)**, adding only `+820K` parameters — powered by custom Blackwell `sm_120` CUDA kernels and achieving Project Hula's top combined marks across reasoning, Lua execution, and unassisted maze navigation.

---

## How Mantis-Turbo Works (In Plain English)

Trapdoor-24M gave each token four parallel register lanes (`mHC`), mixed them with doubly-stochastic weights, and ran a 32-expert micro-MoE. **Mantis-Turbo** adds a dedicated second gear right after every fetch-and-route step so the four lanes can explicitly **compare notes and write signed differences** back to each other:

1. **Fixed-KV Front End (`12 MiB` @ `T=2048`):** Like Trapdoor-24M, a dense Prelude + 4× Sync core builds contextualized token states `h_sync` and latches `(K_mem, V_mem)` once. Prompt prefixes run at `C = 0` cycles with exact asymmetric decoding parity.
2. **Gear A — Fetch & Route:** 4-lane `mHC` scatter/combine (12-step FP32 Sinkhorn) → causal cross-attention over `(K_mem, V_mem)` → 1 shared + top-2 of 32 micro-experts (`d_expert = 256`) → 4-lane writeback.
3. **Gear B — `CompareLanes` (+820K params):** Parameter-free per-lane RMSNorm → rank-32 off-diagonal inter-lane peer attention (`P`) → learned read (`r`) and signed write (`w = tanh(...)`) gates → two-reduction context `c` and **signed normalized peer difference `d`** → dense SwiGLU update `Δ` → signed lane writeback `L ← L + w ⊗ Δ`.
4. **Normalized Exit Boundary:** Combines the weighted 4-lane readout with a normalized skip connection from `h_sync` (`RMSNorm(p) + 0.1 · RMSNorm(h_sync)`) into the token-wise Coda.

```text
  Tokens (up to 2,048; 8,192 byte-level BPE)
         │
         ▼
  ┌───────────────────────────────────────────────────────────┐
  │  Front End (runs ONCE per token; fixed 12 MiB KV cache)   │
  │  Prelude → Sync Core × 4 → h_sync → Causal KV Latch       │
  └──────────────────────────┬────────────────────────────────┘
                             ▼  L^(0) = h_sync + P_lane ∈ R^{4 × 512}
       ╭─────────────────────┴────────────────────────────────╮
       │  Two-Gear Latent Loop (× C cycles; C ∈ {0,3,6,9,12,15})│
       │                                                      │
       │  GEAR A (Fetch & Route):                             │
       │    4-lane mHC → Cross-Attn(K_mem, V_mem)             │
       │    → 1 Shared + Top-2 / 32 Micro-MoE → mHC Writeback │
       │                                                      │
       │  GEAR B (CompareLanes — Compare & Write):            │
       │    Per-lane RMSNorm → Rank-32 off-diagonal peer attn │
       │    → Context c + Signed Peer Difference d            │
       │    → SwiGLU(d, c) → Signed writeback L ← L + w ⊗ Δ   │
       ╰─────────────────────┬────────────────────────────────╯
                             ▼
  ┌───────────────────────────────────────────────────────────┐
  │  Exit Boundary: RMSNorm(readout(L)) + 0.1·RMSNorm(h_sync) │
  │  → Token-wise Coda (SwiGLU 1,280) → Final RMSNorm + Head  │
  └──────────────────────────┬────────────────────────────────┘
                             ▼
                        Next Token
```

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `25,652,976` (`~51 MiB` BF16: `24.83M` Gear A/trunk + `820,096` Gear B) |
| **Core layout** | `1` Prelude + `4` Sync + Latch + `(Gear A + Gear B) × C` + `1` Coda |
| **Compute-matched depths** | `C ∈ {6, 9, 12, 15}` matches Trapdoor-24M `R ∈ {8, 12, 16, 20}` (`C = 9` primary) |
| **Context & vocab** | `2,048` tokens, `8,192` byte-level BPE (tied embeddings) |
| **KV cache (`B=1, T=2048`, BF16)** | **`12.0 MiB`** fixed (independent of `C`; `189 MiB` peak eval VRAM) |
| **1B Pretraining (`RTX 5070 Ti`)** | **`3.27 hrs`**, **`8.26 GiB`** peak VRAM, **`67.7k tok/s`** compiled at `C = 12` |
| **Custom Blackwell (`sm_120`) kernels** | [`kernels/custom/compare_lanes/`](kernels/custom/compare_lanes/) — **`11.72×`** isolated `B=1` decode (`20.0 µs`, 1 launch), **`1.48×`** E2E decode (**`136.1 tok/s`**), `0` memcheck errors |

---

## Experimental Results

Full technical report: **[docs/results/mantis_turbo_technical_report.md](../../docs/results/mantis_turbo_technical_report.md)** · **[Maze Results](../../docs/results/mantis_turbo_maze_results.md)** · **[21-Model Scorecard](../../docs/results/math_lua_model_comparison.md)**

| Benchmark | Result | Checkpoint |
| --- | --- | --- |
| **`math_lua_v1` Pilot Overall** *(21 models, WASM)* | **`16.67%`** (`#1` in 21-model comparison, `90s` / `189 MiB`) | `maze_rollout_m5_rloo` |
| **GSM8K / BBH Boolean / BBH Logical Deduction** | **`3/100`** (`89%`v) · **`78/100`** · **`34/100`** | `maze_rollout_m5_rloo` |
| **MBPP-Lua (`pass@1` / valid / EOS)** | **`1/100`** (`93%` valid / `98%` EOS) | `maze_rollout_m5_rloo` |
| **Raw 1B Base (`math_lua_v1` / valid Lua)** | **`0.67%`** (`6×` Trapdoor base) · **`69%`** runnable Lua | `mantis_turbo_1B_v2_base` |
| **Lua 5.4 Exec (`val_id`) & Plan-to-Code WASM** | **`71.25%`** exact match (record) · **`100.0%` (`200/200`)** `pass@1` | `stage2_pathA` |
| **Frozen Tiny MazeEval (`20` unseen boards)** | **`20/20` (`100.0%`, `0.0%` wall)** · **`16/16`** recovery | `maze_rollout_v2` (`16/20` retained post-RLOO) |
| **Fresh Unseen `4×4–6×6` Mazes (`36` episodes)** | **`34/36` (`94.4%`, `0.0%` wall, `0.663` eff > DFS `0.614`)** | `maze_rollout_v1` (`32/36`, `0.692` eff on `v2`) |
| **Counterfactual Maze Twins (`val` / OOD `6–8` delay)** | **`299/300` (`99.7%`)** · **`104/150` (`69.3%`)** (`0%` suffix-only) | `maze_rollout_v2` / `maze_rollout_v1` |

### Causal Mechanistic Proof
Mantis-Turbo exposes built-in inference interventions (`gear="skip"`, `"flip_diff"`, `"zero_diff"`, `collapse_lanes=True`):
- At `C = 0`, all spatial memory tasks score `0.0%` and scale monotonically with `C = 3 → 6..15`.
- Collapsing the 4 lanes crashes fresh maze solving from **`34/36 → 15/36`** (`32/36 → 10/36` on `v2`).
- Negating Gear B's signed difference (`flip_diff`) drops multi-step solving by **`-7` to `-9` mazes**, and skipping Gear B under trace-dropping (`drop`) collapses chained backtracking from **`47/80 → 2/80`**.

---

## Quickstart Commands

```bash
# 1. Run unit tests (param counts, causality, asymmetric KV parity, Gear B custom kernels)
uv run python -m pytest -v models/mantis_turbo/tests/

# 2. Pre-run GPU VRAM, throughput, and custom kernel latency benchmark
uv run python -m models.mantis_turbo.bench

# 3. 10% pilot or full 1B pretraining (direct or via hula-q)
uv run python -m models.mantis_turbo.train --pilot-scale 0.1
uv run hula-q submit queues/mantis_turbo_1b_v2.yaml

# 4. Evaluate cycle scaling, Lua execution, PrOntoQA pairs, and Gear B interventions
uv run python -m models.mantis_turbo.eval \
  --ckpt runs/mantis_turbo/mantis_turbo_1B_v2/ckpt_final_ema.pt \
  --cycles 0 3 6 9 12 15
```

---

## Files in This Directory

- `config.py` — Exact dimensions, parameter/FLOP/KV math, and WSD curriculum presets
- `model.py` — `MantisTurboTransformer`, `CompareLanes` (Gear B), asymmetric KV cache, and causal intervention switches
- `train.py` — Pretraining trainer with ordered cycle-growth schedule (`C=6 → 12 → {6,9,12}`) and EMA
- `eval.py` — Multi-cycle evaluation, Lua execution, PrOntoQA pairs, and Gear B ablations
- `bench.py` — Training throughput, VRAM gate, and `B=1`/`B=32` custom kernel decode benchmarks
- `kernels/` — Custom Blackwell `sm_120` CUDA kernels (`compare_lanes.cu`: `prep`, `writeback`, single-launch `decode`)
- `tests/` — Pytest suite verifying exact parameter counts, causality, KV parity, and kernel parity

**Further reading:** [docs/results/mantis_turbo_technical_report.md](../../docs/results/mantis_turbo_technical_report.md) · [docs/results/mantis_turbo_maze_results.md](../../docs/results/mantis_turbo_maze_results.md) · [MANTIS_TURBO_TRAINING_PLAN.md](../../MANTIS_TURBO_TRAINING_PLAN.md)
