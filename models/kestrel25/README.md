# Kestrel-25M (`kestrel25`)

<p align="center">
  <img src="assets/kestrel25.jpg" alt="Kestrel-25M Mascot" width="640" />
</p>

> **The short version:** Kestrel-25M is a **25.21M-parameter** looped transformer that moves **all sparse MoE routing outside the loop**: once per token, top-4 of 32 micro-specialists emit four compact basis vectors, and every Burrow iteration runs a single L2-resident dense SwiGLU modulated in the gate basis via a custom fused **FiLM-SwiGLU** CUDA kernel — cutting 1B pretraining time by **21%** over Mantis-Turbo while reaching **`17.00%`** on the `math_lua_v1` pilot after M5.

---

## How Kestrel-25M Works (In Plain English)

Models like Trapdoor-24M and Mantis-Turbo re-run sparse MoE routing (`argsort`, `grouped_mm`, `index_add`) on **every single Burrow step**. **Kestrel-25M** asks whether we can pay the sparse dispatch cost **only once per token** and still keep rich per-step specialization:

1. **Same Fixed-KV Front End (`12 MiB` @ `T=2048`):** Prelude + 4× dense Sync + Causal Memory Latch (`h_sync → K_mem, V_mem`), preserving exact `R = 0` asymmetric prompt prefill.
2. **Once-Per-Token Micro-Specialists (`top-4 of 32`):** Before entering the Burrow (`R > 0`), a router selects **4 of 32** width-256 SwiGLU specialists from `RMS(h_sync)`. They emit four `512`-dim basis vectors `c_0..c_3` (only `4 KiB` transient per active token) plus a bounded shift-invariant router prior `s_prior`.
3. **Dense Loop + Per-Step Gate-Basis FiLM Modulation:** On each Burrow iteration (`R = 8..16`), Kestrel reads `(K_mem, V_mem)` with 4-lane `mHC`, runs a single L2-resident dense SwiGLU (`1.50 MiB` BF16), and lets each 64-channel group of `gate` compute a 4-way softmax over `c_0..c_3` to apply an unbounded **FiLM** shift and multiplicative scale (`1 + gain_scale · mix`) inside a single fused warp-level CUDA kernel.

```text
  Every token:   Prelude → Sync × 4 → h_sync → Causal KV Latch (12 MiB @ T=2048)
                                         │
  Once (R > 0):  h_sync ──▶ Top-4 of 32 Micro-Specialists (f_e=256)
                             └──▶ 4 private basis vectors c[4, 8, 64] + s_prior[4]
                                         │
       ╭─────────────────────────────────┴───────────────────────────╮
       │  Burrow Loop (× R iterations; R=12 primary, 16–24 stretch)  │
       │                                                             │
       │  1. 4-lane mHC Fetch + Cross-Attn over latched (K_mem, V_mem)│
       │  2. Dense W_gu z → gate, up (512 → 1,024; L2-resident)      │
       │  3. Fused CUDA FiLM-SwiGLU (1 warp per 64-ch group):        │
       │     group-RMS(gate) · c_k → 4-way softmax → FiLM shift/scale│
       │     → SiLU(gate_mod) ⊙ (up ⊙ scale_mod)                     │
       │  4. Dense W_down → 4-lane mHC Writeback                     │
       ╰─────────────────────────────────┬───────────────────────────╯
                                         ▼
  Readout:       Per-lane readout → Token-wise Coda (SwiGLU 1,280) → Tied LM Head
```

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `25,210,552` (`48.09 MiB` BF16; optional `E=64` preset `37.81M`) |
| **Specialists & dense core** | `32` specialists (`f_e=256`, top-4 once) + dense Burrow SwiGLU (`512`) + `16` 1D FiLM gains |
| **Context & vocab** | `2,048` tokens, `8,192` byte-level BPE (tied embeddings) |
| **KV cache (`B=1, T=2048`, BF16)** | **`12.0 MiB`** fixed (`+4 KiB` transient specialist basis per active token) |
| **1B Pretraining (`RTX 5070 Ti`)** | **`2h 34m`** (`107.8k pos/s`, **`6.63 GiB`** peak alloc — `41 min` faster than Mantis-Turbo) |
| **Custom Blackwell CUDA kernel** | [`kernels/custom/film_swiglu/`](kernels/custom/film_swiglu/) — **`3.00×`** isolated fwd+bwd (`556.8 µs` vs `1,672.7 µs`), **`2.093 ms/tok`** `B=1` CUDA-Graph decode (`4,255 tok/s` `B=32`), `0` memcheck errors |

---

## Experimental Results

Full reports: **[1B v2 Base Results](../../docs/results/kestrel25_1b_v2_results.md)** · **[Loop Fuel & M5 Post-Training](../../docs/results/kestrel25_v2_posttraining_results.md)** · **[v2 Data Audit](../../docs/audits/kestrel25_1b_pretraining.md)**

### Pretraining Speed & Efficiency vs. Mantis-Turbo (1B v2)

| Metric | Kestrel-25M (`R=12`) | Mantis-Turbo (`C=9`) |
| --- | ---: | ---: |
| **1B Wall Time / Throughput** | **`2h 34m 34s`** (**`107.8k pos/s`**) | `3h 15m 58s` (`85.1k pos/s`) |
| **Peak Allocated VRAM** | **`6.63 GiB`** | `8.26 GiB` |
| **EMA Val Loss (mid depth)** | `1.9495` | **`1.9191`** |
| **Raw Base `math_lua_v1` Pilot** | **`5.33%`** (`45%` bool, `1/100` `mbpp-lua`) | `0.67%` |
| **Direct Lua Exec (familiar / deeper)** | `113/200` / `31/200` | **`138/200`** / **`35/200`** |

### Post-Training Progression (`math_lua_v1` Pilot, `R=12`, EMA)

| Task | v2 Base | Stage 2 (Loop Fuel) | M5 Align SFT |
| --- | ---: | ---: | ---: |
| GSM8K (`/100`) | `0` | `0` | **`3`** (`87%` valid) |
| BBH Boolean / Deduction / Tracking | `45` / `0` / `0` | **`73`** / `0` / `0` | `68` / **`36`** / **`34`** |
| MBPP-Lua WASM `pass@1` (`/100`) | `1` | `0` | **`2`** (`99%` valid, `0` caps) |
| **Pilot Domain Average** | `5.33%` | `8.11%` | **`17.00%`** |
| Diagnostics (`/96`) | `1/96` | `9/96` | **`24/96`** |

### Causal Component Ablations (`R=12`, Base / M5)
- **Collapsing 4 lanes:** `+1.586` (base) / `+1.885` (M5) val loss spike.
- **Disabling FiLM conditioning:** `+1.012` (base) / `+0.970` (M5) val loss; familiar Lua drops `115/200 → 22/200`.
- **Uniform specialist mixture:** `+0.241` (base) / `+0.205` (M5) val loss; familiar Lua drops `115/200 → 67/200`.
- **Caveats noted in post-training review:** M5's jump on three-choice BBH tasks came primarily from format unlock with strong `(A)` bias, and Kestrel showed flat depth gains past `R = 8` on v2; a cleaner deduplicated **`--mix v3_1b`** pretraining pipeline (verified with `0` exact 16-token train/val overlaps in [`docs/audits/kestrel25_v3_replay.json`](../../docs/audits/kestrel25_v3_replay.json)) is ready for v3 runs.

---

## Quickstart Commands

```bash
# 1. Run unit tests (param counts, FiLM-SwiGLU kernel parity, causality, KV cache)
uv run python -m pytest -v models/kestrel25/tests/

# 2. Pre-run GPU VRAM, throughput, and fused kernel benchmark
uv run python -m models.kestrel25.bench

# 3. Pretraining (default v3 clean mix: 100M pilot or 1B full run)
uv run hula-q submit queues/kestrel25_pilot_100m_v3.yaml
uv run hula-q submit queues/kestrel25_1b_v3.yaml

# 4. Evaluate depth scaling (R=0..16), Lua execution, and FiLM interventions
uv run python -m models.kestrel25.eval \
  --ckpt runs/kestrel25/kestrel25_1B_v2/ckpt_final_ema.pt \
  --depths 0 4 8 12 16
```

---

## Files in This Directory

- `config.py` — Exact `25.21M` parameter math (`E=32` / `E=64`), FLOP accounting, and v2/v3 schedules
- `model.py` — `Kestrel25Transformer`, once-per-token specialist preparation, FiLM-modulated Burrow, and ablations
- `train.py` — Muon + AdamW trainer with deterministic recovery, single-pass shard verification, and EMA
- `eval.py` — Depth sweeps, Lua execution, and FiLM/lane/mixture intervention suite
- `bench.py` — Fused kernel verification, training throughput, and CUDA Graph decode benchmark
- `kernels/` — Custom Blackwell `sm_120` fused FiLM-SwiGLU CUDA kernel (`kernels/custom/film_swiglu/`) + FP32 reference
- `tests/` — Pytest suite covering parameter counts, permutation/shift invariance, causality, and kernel parity

**Further reading:** [docs/model_concepts/kestrel25_concept.md](../../docs/model_concepts/kestrel25_concept.md) · [docs/results/kestrel25_1b_v2_results.md](../../docs/results/kestrel25_1b_v2_results.md) · [docs/results/kestrel25_v2_posttraining_results.md](../../docs/results/kestrel25_v2_posttraining_results.md)
