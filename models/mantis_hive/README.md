# Mantis-Hive (`mantis_hive`)

<p align="center">
  <img src="assets/mantis_hive.jpg" alt="Mantis-Hive Mascot" width="640" />
</p>

> **The short version:** Mantis-Hive is a **50.33M-parameter** dual-memory variant of Mantis-Prime that publishes a **second causal KV memory bank after cycle 3** (`+263K` params, `14 MiB` total KV @ `T=2048`) so later tokens can alternate between reading raw prompt context and reading earlier tokens' mid-thought latent states — testing whether cross-token latent snapshots help multi-step reasoning.

---

## How Mantis-Hive Works (In Plain English)

In Trapdoor-24M, Mantis-Turbo, and Mantis-Prime, every token's Burrow loop is strictly isolated from later loops of earlier tokens because `(K_mem, V_mem)` is latched *before* looping begins. **Mantis-Hive** tests the opposite hypothesis:

> *What if every token publishes a compact snapshot of its thoughts partway through the loop (at cycle 3), so later tokens can cross-attend into what earlier tokens already figured out?*

1. **Shared 50M Backbone:** Identical to Mantis-Prime (`4` independent Sync blocks, `64`-expert Gear A + `1` shared expert, `4`-lane `mHC`, dense Gear B `CompareLanes`).
2. **Dual Causal Memories (`M_0` and `M_3`):**
   - **Memory 0 (`M_0`):** Latched right after Sync (`h_sync`), identical to Prime.
   - **Memory 1 (`M_3`):** After cycle 3 completes, each position projects its pooled 4-lane state into a second causal KV bank (`+2 MiB` KV → `14 MiB` total at `T = 2,048`).
   - On subsequent cycles, Gear A alternates reads between `M_0` and `M_3` (with built-in ablation modes `memory_mode ∈ {"hive", "original", "self", "sync"}` to verify causal reliance).
3. **Asymmetric Prefix Cost:** Because `M_3` is published at cycle 3, cached prompt prefixes execute `3` cycles instead of `0`, while generated tokens run the full requested depth (`C = 9` default).

```text
  Tokens (up to 2,048; 8,192 byte-level BPE)
         │
         ▼
  ┌────────────────────────────────────────────────────────────┐
  │  Prelude → Sync_0..3 (4 distinct) → h_sync                 │
  │  → Memory Latch 0 (M_0): raw contextual KV bank            │
  └──────────────────────────┬─────────────────────────────────┘
                             ▼
  ┌────────────────────────────────────────────────────────────┐
  │  Cycles 1..3 (Two-Gear Loop reading M_0)                   │
  │  → Publish Memory Latch 1 (M_3): mid-thought latent KV!    │
  └──────────────────────────┬─────────────────────────────────┘
                             ▼
       ╭─────────────────────┴─────────────────────────────────╮
       │  Cycles 4..C (alternating reads between M_0 and M_3)  │
       │  GEAR A: 4-lane mHC + Cross-Attn(M_0 or M_3)          │
       │          + 1 Shared + Top-2 of 64 Micro-Experts       │
       │  GEAR B: Dense CompareLanes (signed 4-lane writeback) │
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
| **Exact parameters** | `50,331,312` (`+262,720` over Mantis-Prime for the second causal memory latch) |
| **Core layout** | `1` Prelude + `4` independent Sync + `M_0` Latch + Cycles `1..3` → `M_3` Latch + Cycles `4..C` + `1` Coda |
| **Context & vocab** | `2,048` tokens, `8,192` byte-level BPE (pinned v3 pools, seed `1729`) |
| **KV cache (`B=1, T=2048`, BF16)** | **`14.0 MiB`** fixed (`7` banks: Prelude + 4 Sync + `M_0` + `M_3`) |
| **RTX 5070 Ti inference (`C=9`)** | **`~160 tok/s`** steady `B=1` decode · `14.5–14.6 ms` prefill (`512` tok) |
| **RTX 5070 Ti training (`B_micro=4`)** | `55.1k` (`C=6`) / `43.4k` (`C=9`) / `35.3k` (`C=12`) pos/s (`12.8 GiB` reserved, compiled FlexAttn) |

---

## Experimental Results (1B Base → Loop-Fuel Path A → M5 SFT)

Full reports: **[Mantis-50M 3-Model Comparison](../../docs/results/mantis50_1b_design_comparison.md)** · **[Hive & Raptor Post-Training](../../docs/results/mantis_hive_raptor_1b_posttrain_benchmarks.md)** · **[Prime vs. Hive 1B](../../docs/results/mantis_prime_vs_hive_1b.md)**

| Evaluation (`C = 9`) | 1B Base (Raw) | Loop-Fuel Path A (EMA) | M5 Align SFT (EMA) |
| --- | ---: | ---: | ---: |
| **`math_lua_v1` Pilot Overall** | **`7.44%`** *(50M base leader)* | `8.89%` | **`17.44%`** *(highest numerical M5)* |
| **BBH Boolean / Order / Track (`/100`)** | `58` / `0` / `0` | `79` / `1` / `0` | **`82`** / `33` / **`39`** |
| **MBPP-Lua WASM `pass@1` (`/100`)** | **`3`** | `0` | `1` |
| **PrOntoQA 1–3 hop / 4–5 hop pairs (`/200`)** | `1` / `0` | `76` / `13` | `73` / `17` |
| **Paired Lua Execution (`/600`)** | `224` (`37.3%`) | **`251` (`41.8%`)** | `192` (`32.0%`) |
| **Shared Validation Loss (`↓`)** | **`1.9049`** | `2.1939` | `2.4756` |

### Causal Memory Interventions (`C = 9`, M5 EMA)
Hive genuinely relies on its published `M_3` memory bank, even though it trailed Prime on Lua and Raptor on multi-hop rules:

| Inference Intervention | Short Rules (`/200`) | Long Rules (`/200`) | Paired Lua (`/600`) |
| --- | ---: | ---: | ---: |
| **Normal (`hive`, alternating `M_0` & `M_3`)** | **`73`** | **`17`** | **`192`** |
| **`self` (token reads only its own cycle-3 snapshot)** | `12` | `4` | `0` |
| **`original` (read `M_0` on every cycle)** | `0` | `0` | `1` |

**Takeaway:** Hive reached the highest raw base pilot score (`7.44%`, `3/100` `mbpp-lua`), highest BBH Boolean (`82/100`), and highest numerical M5 pilot (`17.44%`, overlapping Prime and Raptor within 95% CIs), and proved strong dependence on cross-position `M_3` snapshots. However, it lagged Raptor sharply on multi-hop PrOntoQA (`73` vs `195` short pairs), making Hive an instructive memory baseline rather than the default 50M backbone.

---

## Quickstart Commands

```bash
# 1. Run unit tests (dual-memory causality, memory_mode switches, cached generation parity)
uv run python -m pytest -q models/mantis_hive/tests tests/test_mantis50_data.py

# 2. Pretraining (local GPU via hula-q, or single H100 on Modal — see docs/guides/modal_hive.md)
uv run hula-q submit queues/mantis_hive_pilot_100m.yaml
uv run hula-q submit queues/mantis_hive_full_2b.yaml

# 3. Post-training (Loop Fuel Path A + M5 Alignment SFT)
uv run hula-q submit queues/mantis_hive_1b_stage2_m5.yaml
```

---

## Files in This Directory

- `config.py` — `MantisHiveModelConfig` (`50.33M`, `memory_mode ∈ {"hive", "original", "self", "sync"}`)
- `model.py` — `MantisHiveTransformer`, dual-memory latch (`M_0` + `M_3`), and asymmetric prefix caching (`C=3` prefix)
- `train.py` — CLI wrapper into the shared [`models/mantis50/`](../mantis50/) trainer
- `preflight.py` — GPU VRAM, FlexAttention throughput, isolation, and cached decode verification
- `tests/` — Pytest suite verifying dual-memory causality, intervention switches, and cache parity

**Further reading:** [docs/model_concepts/mantis_hive_concept.md](../../docs/model_concepts/mantis_hive_concept.md) · [docs/guides/modal_hive.md](../../docs/guides/modal_hive.md) · [docs/results/mantis50_1b_design_comparison.md](../../docs/results/mantis50_1b_design_comparison.md)
