# Mantis-Prime (`mantis_prime`)

<p align="center">
  <img src="assets/mantis_prime.jpg" alt="Mantis-Prime Mascot" width="640" />
</p>

> **The short version:** Mantis-Prime is the **50.07M-parameter** clean-scaling baseline of Project Hula's Mantis-50M family: it unties the four **Sync** front-end blocks into independent weights, doubles Gear A's routed Micro-MoE bank to **64 experts** (`top-2` + `1` shared), keeps a single `12 MiB` causal KV latch and dense Gear B `CompareLanes`, and delivers Project Hula's **fastest 50M decode (`170 tok/s`)** and **strongest 50M paired Lua execution (`293/600` pairs)**.

---

## How Mantis-Prime Works (In Plain English)

When scaling Mantis-Turbo from `25.65M` to `50M` parameters, we designed three controlled architectures on the exact same `1B` v3 data stream and seed (`1729`) to isolate what matters most: **[Mantis-Prime](README.md)** (clean capacity scaling), **[Mantis-Hive](../mantis_hive/README.md)** (dual causal memory), and **[Mantis-Raptor](../mantis_raptor/README.md)** (dual-gear expert routing).

**Mantis-Prime** keeps Mantis-Turbo's proven two-gear loop intact and invests the extra `24.4M` parameters into two high-leverage places:
1. **Four independently weighted Sync blocks:** Rather than looping one shared Sync block four times, Prime gives each Sync step its own weights—building richer contextual representations before closing the `12 MiB` causal memory latch.
2. **Doubled Gear A expert bank (`64` routed experts):** Each cycle fetches from the latched memory and routes to `top-2` of `64` micro-experts (plus `1` shared expert) before running dense Gear B `CompareLanes` over the 4 `mHC` lanes.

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
       │  Two-Gear Loop (× C cycles; C = 6 → 12, eval C = 9)   │
       │                                                       │
       │  GEAR A: 4-lane mHC → Cross-Attn(K_mem, V_mem)        │
       │          → 1 Shared + Top-2 of 64 Micro-Experts       │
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
| **Exact parameters** | `50,068,592` (controls: `--tie-sync` `40.63M`, `--n-routed-experts 32` `37.45M`, `--top-k 4` `50.07M`) |
| **Core layout** | `1` Prelude + `4` independent Sync + Latch + `(Gear A [64 exp] + Dense Gear B) × C` + `1` Coda |
| **Context & vocab** | `2,048` tokens, `8,192` byte-level BPE (pinned v3 pools, seed `1729`) |
| **KV cache (`B=1, T=2048`, BF16)** | **`12.0 MiB`** fixed (6 banks; prompt prefix runs at `C = 0`) |
| **RTX 5070 Ti inference (`C=9`)** | **`166.8–170 tok/s`** steady `B=1` decode · `8.95–14.36 ms` TTFT (`max logit err <= 0.0156`) |
| **RTX 5070 Ti training (`B_micro=4`)** | `56.6k` (`C=6`) / `44.7k` (`C=9`) / `36.1k` (`C=12`) pos/s (`12.6 GiB` reserved, no grad-ckpt) |

---

## Experimental Results (1B Base → Loop-Fuel Path A → M5 SFT)

Full reports: **[Mantis-50M 3-Model Comparison](../../docs/results/mantis50_1b_design_comparison.md)** · **[Prime Post-Training Report](../../docs/results/mantis_prime_1b_posttraining_results.md)** · **[Prime vs. Hive 1B](../../docs/results/mantis_prime_vs_hive_1b.md)** · **[Prime 1B Benchmarks](../../docs/results/mantis_prime_1b_benchmarks.md)**

All scores below use `C = 9` cycles on the matched RTX 5070 Ti evaluation suite. Pair metrics require **both** changed-input sides to be exact.

| Evaluation | 1B Base (Raw) | Loop-Fuel Path A (EMA) | M5 Align SFT (EMA) |
| --- | ---: | ---: | ---: |
| **PrOntoQA 1–3 hop pairs (`/200`)** | `2` (`1.0%`) | `141` (`70.5%`) | **`163` (`81.5%`)** |
| **PrOntoQA 4–5 hop pairs (`/200`)** | `0` (`0.0%`) | `21` (`10.5%`) | **`33` (`16.5%`)** |
| **Paired Lua Execution (`/600`)** | `266` (`44.3%`) | **`293` (`48.8%`)** *(50M leader)* | `242` (`40.3%`) |
| **Read Familiar / Deeper Lua (`/200`)** | `56.5%` / `15.5%` | **`59.5%` / `16.5%`** | `54.0%` / `15.5%` |
| **MBPP-Lua WASM `pass@1` (`/100`)** | `1` | `0` | **`3`** *(50M leader)* |
| **`math_lua_v1` Pilot Overall** | `1.67%` | `8.33%` | **`16.11%`** (`33/96` diag) |
| **Shared Validation Loss (`↓`)** | **`1.9054`** | `2.2117` | `2.4288` |

### Key Takeaways
- **50M Lua execution leader:** Prime led both Hive and Raptor on paired Lua execution at every stage (`266 → 293 → 242` pairs), with the largest gains on table pointers (`54/100`) and local functions (`23/100`), and solved **`3/100` MBPP-Lua** tasks after M5.
- **Fastest 50M decode:** At `C = 9`, Prime decodes at **`~170 tok/s`** (`B=1`), faster than Hive (`160 tok/s`) and Raptor (`123 tok/s`).
- **Diagnostic honesty:** On `math_lua_v1`, Prime's M5 jump on three-choice ordering/tracking came from format unlock with strong `(B)` bias, and M5 regressed paired Lua (`293 → 242`), making the **Path A EMA** checkpoint the strongest starting point for Lua-focused follow-ups.

---

## Quickstart Commands

```bash
# 1. Run unit tests (architecture, causality, KV parity, data manifest)
uv run python -m pytest -q models/mantis_prime/tests tests/test_mantis50_data.py

# 2. Launch 100M pilot, 1B continuation, or fresh 2B pretraining via hula-q
uv run hula-q submit queues/mantis_prime_pilot_100m.yaml
uv run hula-q submit queues/mantis_prime_continue_1b.yaml
uv run hula-q submit queues/mantis_prime_full_2b.yaml

# 3. Post-training (Loop Fuel Path A + M5 Alignment SFT)
uv run hula-q submit queues/mantis_prime_1b_stage2_m5.yaml

# 4. Run matched benchmark suite
uv run hula-q submit queues/mantis_prime_1b_benchmarks.yaml
```

---

## Files in This Directory

- `config.py` — `MantisPrimeModelConfig` (`50.07M` default + `--tie-sync`, `--n-routed-experts`, `--top-k` controls)
- `model.py` — `MantisPrimeTransformer` with 4 independent Sync blocks and 64-expert Gear A
- `train.py` — CLI wrapper into the shared [`models/mantis50/`](../mantis50/) trainer (`MANTIS50_TRAINING_PLAN.md`)
- `preflight.py` — GPU VRAM, throughput, causal isolation, and cached decode verification
- `tests/` — Unit tests for parameter counts, top-2/top-4 routing, and cached generation parity

**Further reading:** [docs/model_concepts/mantis_prime_concept.md](../../docs/model_concepts/mantis_prime_concept.md) · [MANTIS50_TRAINING_PLAN.md](../../MANTIS50_TRAINING_PLAN.md) · [docs/results/mantis50_1b_design_comparison.md](../../docs/results/mantis50_1b_design_comparison.md)
