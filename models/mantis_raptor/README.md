# Mantis-Raptor (`mantis_raptor`)

<p align="center">
  <img src="assets/mantis_raptor.jpg" alt="Mantis-Raptor Mascot" width="640" />
</p>

> **The short version:** Mantis-Raptor is a **50.07M-parameter** dual-routed looped transformer that splits Mantis-Prime's 64 experts into **two separate 32-expert banks — one in Gear A (context fetch) and one in Gear B (lane comparison)** — achieving Project Hula's **strongest 50M multi-hop rule following (`195/200` 1–3 hop pairs, `83/200` 4–5 hop pairs)**, lowest 50M validation loss (`1.896`), and **`33/36` (`0` wall hits) unseen maze solves** after route training.

---

## How Mantis-Raptor Works (In Plain English)

In Mantis-Turbo and Mantis-Prime, only **Gear A** has routed micro-experts; **Gear B (`CompareLanes`)** uses a single dense SwiGLU for every token and every cycle. **Mantis-Raptor** asks:

> *What happens if we keep the exact same `50.07M` parameter count as Mantis-Prime, but split the 64 experts into **32 experts in Gear A** and **32 experts in Gear B** so the model can also choose specialized comparison/write experts on every cycle?*

1. **Same 50M Front End & `12 MiB` KV Cache:** `4` independently weighted Sync blocks + `1` Causal Memory Latch (`h_sync → K_mem, V_mem`), with zero-cycle asymmetric prompt prefill.
2. **Dual-Bank Routing (`32 / 32`, `top-2` in each gear):**
   - **Gear A (`32` experts + `1` shared):** Reads `(K_mem, V_mem)` and routes to `top-2` fetch experts.
   - **Gear B (`32` experts + dense compare):** Computes the signed 4-lane peer difference, routes to `top-2` comparison experts, combines dense + routed updates, and writes back to the 4 lanes with a signed gate `w`.
3. **First-Class Mechanistic Switches (`RaptorRouting`):** Supports zero-training causal probes (`disable_routed_b`, `freeze_first_b`, `flip_diff_fixed_b`) to prove exactly how much Gear B's routed experts contribute.

```text
  Tokens (up to 2,048; 8,192 byte-level BPE)
         │
         ▼
  ┌────────────────────────────────────────────────────────────┐
  │  Front End (runs ONCE per token; fixed 12 MiB KV @ T=2048) │
  │  Prelude → Sync_0 → Sync_1 → Sync_2 → Sync_3 (4 distinct)  │
  │  → Causal Memory Latch: (K_mem, V_mem) = Latch(h_sync)     │
  └──────────────────────────┬─────────────────────────────────┘
                             ▼  4 lanes initialized from h_sync
       ╭─────────────────────┴─────────────────────────────────╮
       │  Dual-Routed Two-Gear Loop (× C cycles; eval C = 9)   │
       │                                                       │
       │  GEAR A: 4-lane mHC → Cross-Attn(K_mem, V_mem)        │
       │          → 1 Shared + Top-2 of 32 Fetch Experts       │
       │                                                       │
       │  GEAR B: CompareLanes (signed 4-lane peer diff)       │
       │          → Dense Compare + Top-2 of 32 Compare Experts│
       │          → Signed writeback L ← L + w ⊗ Δ_total       │
       ╰─────────────────────┬─────────────────────────────────╯
                             ▼
  ┌────────────────────────────────────────────────────────────┐
  │  Normalized Exit → Token-wise Coda → Final RMSNorm + Head  │
  └──────────────────────────┬─────────────────────────────────┘
                             ▼
                        Next Token
```

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `50,068,592` (exact parameter match to Mantis-Prime) |
| **Expert banks** | Gear A: `1` shared + `32` routed (`top-2`) · Gear B: dense compare + `32` routed (`top-2`) |
| **Context & vocab** | `2,048` tokens, `8,192` byte-level BPE (pinned v3 pools, seed `1729`) |
| **KV cache (`B=1, T=2048`, BF16)** | **`12.0 MiB`** fixed (6 banks; prompt prefix runs at `C = 0`) |
| **RTX 5070 Ti inference (`C=6 / 9 / 12`)** | **`165`** / **`123`** / **`101 tok/s`** steady `B=1` decode (`max logit err <= 0.0078`) |
| **RTX 5070 Ti training (`B_micro=4`)** | `51.6k` (`C=6`) / `39.5k` (`C=9`) / `31.6k` (`C=12`) pos/s (`14.3 GiB` reserved, no grad-ckpt) |

---

## Experimental Results

Full reports: **[Mantis-50M 3-Model Comparison](../../docs/results/mantis50_1b_design_comparison.md)** · **[Hive & Raptor Post-Training](../../docs/results/mantis_hive_raptor_1b_posttrain_benchmarks.md)** · **[Raptor Maze Routes v3 (`33/36`)](../../docs/results/mantis_raptor_maze_routes_v3.md)** · **[Direct Maze RL Pilot](../../docs/results/mantis_raptor_1b_m5_maze_rl_pilot_v1.md)**

### 1B Base → Loop-Fuel Path A → M5 SFT (`C = 9`)

| Evaluation | 1B Base (Raw) | Loop-Fuel Path A (EMA) | M5 Align SFT (EMA) |
| --- | ---: | ---: | ---: |
| **PrOntoQA 1–3 hop pairs (`/200`)** | `2` (`1.0%`) | `194` (`97.0%`) | **`195` (`97.5%`)** *(50M leader!)* |
| **PrOntoQA 4–5 hop pairs (`/200`)** | `0` (`0.0%`) | `81` (`40.5%`) | **`83` (`41.5%`)** *(2.5× Prime, 4.9× Hive!)* |
| **Paired Lua Execution (`/600`)** | `228` (`38.0%`) | **`258` (`43.0%`)** | `212` (`35.3%`) |
| **Deeper Lua Exec D4 (`/200`)** | — | `29` (`14.5%`) | **`35` (`17.5%`)** *(50M M5 leader)* |
| **`math_lua_v1` Pilot Overall** | — | `8.33%` | **`16.56%`** (`3/100` GSM8K, `25/96` diag) |
| **Shared Validation Loss (`↓`)** | **`1.896`** *(best 50M)* | `2.1589` | `2.3197` |

### Maze Route Training (`sft_v1/maze`, v3 Routes + Pairs)
Adding 1,000 updates of mixed successful DFS routes and paired histories on top of Raptor M5 lifted fresh unseen maze solving from **`0/36 → 33/36` (`91.7%`)** with **`0/682` wall hits** (`12/12` `4×4`, `11/12` `5×5`, `10/12` `6×6`), **`19/20`** Tiny MazeEval, and **`294/300`** validation pairs.

### Causal Gear B Routing Interventions (`C = 9`, M5 EMA)

| Inference Intervention | Short Rules (`/200`) | Long Rules (`/200`) | Paired Lua (`/600`) |
| --- | ---: | ---: | ---: |
| **Normal Raptor** | **`195`** | **`83`** | **`212`** |
| **Freeze Gear B expert IDs at cycle 1 (`freeze_first_b`)** | `186` (`-9`) | `78` (`-5`) | `141` (**`-71`**) |
| **Disable Gear B routed experts (`disable_routed_b`)** | `166` (**`-29`**) | `37` (**`-46`**) | `36` (**`-176`**) |

**Takeaway:** Removing Gear B's routed experts cuts long-rule pair accuracy by more than half (`83 → 37`) and collapses paired Lua (`212 → 36`), confirming that Raptor's second expert bank does heavy algorithmic work.

---

## Experimental Raptor Successor Variants

Four focused follow-up architectures extend `mantis_raptor` in-repo (see [docs/model_concepts/mantis_raptor_successor_experiments.md](../../docs/model_concepts/mantis_raptor_successor_experiments.md)):
- **[Mantis-Raptor-Split](../mantis_raptor_split/README.md)** — Zero-initialized per-expert Gear B lane write corrections (`+4..196` params) so dense and routed updates can write to different lanes.
- **[Mantis-Raptor-Asymmetric](../mantis_raptor_asymmetric/README.md)** — Parameter-matched `48/16` and `16/48` expert reallocations across Gear A and Gear B.
- **[Mantis-Raptor-Adaptive](../mantis_raptor_adaptive/README.md)** — Lightweight 3-class early-exit controller at cycle 6 (`+522..16.8K` params) over a frozen Raptor checkpoint.
- **[Mantis-Raptor-Memory](../mantis_raptor_memory/README.md)** — Episodic retrieval buffer over the last 64 completed interactions (`16 KiB` extra state, `+131K` params) with a learned null slot.

---

## Quickstart Commands

```bash
# 1. Run unit tests (dual-bank routing, causality, KV parity, RaptorRouting probes)
uv run python -m pytest -q models/mantis_raptor/tests models/mantis50/tests tests/test_mantis50_data.py

# 2. Local GPU pretraining (100M pilot or fresh 2B) via hula-q
uv run hula-q submit queues/mantis_raptor_pilot_100m.yaml
uv run hula-q submit queues/mantis_raptor_full_2b.yaml

# 3. Single L40S cloud training on Modal (100M pilot -> 1B continuation)
uv run modal run --detach scripts/modal_raptor.py
uv run modal run --detach scripts/modal_raptor.py --continue-to-1b

# 4. Post-training (Loop Fuel Path A + M5 SFT, and v3 Maze Routes)
uv run hula-q submit queues/mantis_raptor_1b_stage2_m5.yaml
uv run hula-q submit queues/mantis_raptor_maze_routes_v3.yaml
```

---

## Files in This Directory

- `config.py` — `MantisRaptorModelConfig` (`50.07M`, dual 32/32 expert banks)
- `model.py` — `MantisRaptorTransformer`, dual-routed Gear B, and `RaptorRouting` causal intervention probes
- `train.py` — CLI wrapper into the shared [`models/mantis50/`](../mantis50/) trainer
- `preflight.py` — GPU VRAM, throughput, numerical parity, and cached decode verification
- `tests/` — Pytest suite verifying parameter counts, dual-bank dispatch, causality, and intervention parity

**Further reading:** [docs/model_concepts/mantis_raptor_concept.md](../../docs/model_concepts/mantis_raptor_concept.md) · [MANTIS50_TRAINING_PLAN.md](../../MANTIS50_TRAINING_PLAN.md) · [docs/results/mantis50_1b_design_comparison.md](../../docs/results/mantis50_1b_design_comparison.md)
