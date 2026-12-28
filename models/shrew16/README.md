# Shrew-16M (`shrew16`)

<p align="center">
  <img src="assets/shrew16.jpg" alt="Shrew-16M Mascot" width="640" />
</p>

> **The short version:** Shrew-16M is a tiny **16.6M-parameter** (`31.7 MiB` in BF16) language model that runs **4 to 8+ fast loops** through a compact 2-block core — and on **every single loop**, each token can switch to **different tiny specialist micro-experts** out of a shared toolbox of 16.

---

## How Shrew-16M Works (In Plain English)

When you loop a *regular* dense transformer (like Loop30 or Gecko-50M), every lap has to reuse the exact same feed-forward neurons. That works well for 2 passes, but if you push to 6 or 8 laps, all the stages of thinking start crowding each other out — and raw language-modeling loss pays a tax.

**Shrew-16M** fixes that with three simple ideas:

1. **A tiny toolbox of 16 micro-experts:** Each core block holds **1 always-on shared expert** plus **16 tiny routed micro-experts** (`width 256` each) and only wakes up the **top 2** per token on each lap. That keeps active compute super small (**`2.66M` params per lap**) while letting the model store a rich set of specialized skills inside **`20.7 MiB`** (small enough to stay hot in GPU L2 cache!).
2. **A "how much have I changed?" router (`h - e`):** Instead of hard-coding "Lap 1, Lap 2, Lap 3…", the router looks at both the current thought `h` and how far it has moved from the original input `h - e`. On Lap 1, `h - e ≈ 0`, so it naturally grabs early-stage experts; by Lap 6, it switches to refinement/checking experts — and because it has no fixed lap table, you can stretch it to **12 or 16 laps at test time**!
3. **A safety tether (`Convex Anchor Gate`):** Before every lap, a per-channel gate blends the evolving thought `h` back with the frozen starting state `e` using `(1 - γ)·h + γ·e` where `γ ∈ (0, 1)`. That guarantees hidden numbers can never blow up over many laps, while letting each channel either act as a sticky memory register (`γ → 0`) or refresh from the original token (`γ → 1`).

```text
  Tokens (up to 2,048)
         │
         ▼
  ┌───────────────────────────┐
  │   Tied Token Embeddings   │   8,192 vocab × 384 width
  └────────────┬──────────────┘
               ▼
  ┌───────────────────────────┐
  │     Prelude Block (×1)    │───▶ saves frozen anchor `e`
  └────────────┬──────────────┘                │
               │ (h_0 = e)                     │
               ▼                               ▼
       ╭───────┴────────────────────────┬──────────────╮
       │                                │ Convex Anchor│  h ← (1-γ)·h + γ·e
       │                                │   γ ∈ (0,1)  │  (never explodes or forgets!)
       │                                └──────┬───────┘
       │  Loop R times                         ▼
       │  • Train: R ∈ {2,4,6,8}   ┌───────────────────────────┐
       │  • Eval:  R = 6 (14 blk)  │  Core Block c0 & c1 (×2)  │
       │  • OOD:   R = 12..16!     │  ┌─────────────────────┐  │
       │                           │  │ GQA Attn (6Q / 2KV) │  │
       ╰───────────────────────────│  └──────────┬──────────┘  │
                                   │             ▼             │
                                   │  ┌─────────────────────┐  │
                                   │  │ Delta Router [h,h-e]│  │
                                   │  └──┬────────────────┬─┘  │
                                   │     ▼                ▼    │
                                   │ [1 Shared] + [Top-2 of 16]│
                                   │  Micro-Experts (f_e=256)  │
                                   └─────────────┬─────────────┘
                                                 │
             (Dual-exit training also            │
              supervises a mid-lap exit!) ───────┼──▶ Fast Draft Exit (R=1 or 2)
                                                 ▼
                                   ┌───────────────────────────┐
                                   │      Coda Block (×1)      │
                                   └─────────────┬─────────────┘
                                                 ▼
                                   ┌───────────────────────────┐
                                   │  Final RMSNorm + LM Head  │
                                   └─────────────┬─────────────┘
                                                 ▼
                                            Next Token
```

---

## Why Cross-Loop Routing Matters

Because load balancing (`b_bal`) is pooled across **all laps combined**, Shrew isn't forced to use the same experts on every lap. A hard token can walk a *trajectory* through different micro-experts as it thinks:

```text
  Lap 1  (h - e ≈ 0)  ──▶ Router picks [E02, E07]   (e.g. token syntax & context fetch)
  Lap 3  (evolving)   ──▶ Router picks [E11, E14]   (e.g. variable / pointer hops)
  Lap 6  (converging) ──▶ Router picks [E04, E15]   (e.g. answer check & formatting)
```

We even build a **zero-training kill-switch test** right into training & eval (`--freeze-loop1-routing`): lock every token to its Lap-1 expert picks for Laps 2–6. If loss and accuracy drop, cross-loop re-routing is provably doing real algorithmic work!

---

## Bonus Trick: Lossless Self-Speculative Drafting

Because Shrew trains with **dual-exit supervision** (`85%` loss on the final lap + `15%` loss on a random earlier lap), its `R = 1` shallow path (`5.2M` active params) already predicts good tokens. At inference, Shrew can **speculate with itself**:

```text
  1. Fast Shrew (R=1, 4 layers) drafts 4 next tokens quickly:     [t1] → [t2] → [t3] → [t4]
  2. Deep Shrew (R=6, 14 layers) verifies all 4 in ONE pass:      [ ✓  ,  ✓  ,  ✓  ,  ✗ → fix ]
  3. Output is 100% mathematically identical to greedy R=6 decoding!
```

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact stored parameters** | `16,617,216` (`31.7 MiB` BF16 total · `20.7 MiB` shared core · `254 MiB` FP32 + AdamW) |
| **Active params (excl. embed)** | `5.21M` (`R=1`) · `13.18M` (`R=4`) · **`18.49M` (`R=6`)** · `23.81M` (`R=8`) · `34.44M` (`R=12`) |
| **Core layout** | `1` dense prelude + `2` MoE core blocks × `R` + `1` dense coda (`d=384`, GQA `6Q/2KV`, `h_d=64`) |
| **Context & vocab** | `2,048` primary (`4,096` supported), `8,192` byte-level BPE (reuses existing `loop30` shards!) |
| **KV cache (`B=1`, BF16)** | `14.0 MiB` (`T=2048, R=6`, per-loop) · **`4.0 MiB`** (`T=2048`, any `R`, with `--kv-policy loop1_shared`) |
| **Built-in controls** | `ctrl_dense_loop` (`16.59M`, dense core, no routing) · `ctrl_dense_1pass` (`16.67M`, 10-layer non-looped) |

---

## Experimental Results (1B Pretraining & Custom Blackwell Decode Kernel)

Full report: **[docs/model_concepts/shrew16_results.md](../../docs/model_concepts/shrew16_results.md)**

- **Punches above its weight class:** Trained for `1.0B` tokens in **`94.9 min`** (`6.63 GiB` VRAM, `203.3 PF` — `43%` fewer parameters and `27%` fewer FLOPs than `Loop30`), `Shrew-16M` at `R = 6` reached **`val_loss = 2.4905`**, beating 29.4M `Loop30` on English prose (`3.1690` vs `3.1901`) and Synth ID EM (`12.0%` vs `10.8%`, with `37.5%` ID / `20.0%` OOD on Dyck/Counter).
- **Smooth depth scaling & zero collapse at `R = 12`:** Scaling `R = 1 → 6` cut held-out loss by **`-0.2003` nats** (`2.6908 → 2.4905`), and stretching 50% past max training depth to `R = 12` (26 executed blocks) drifted by only **`+0.0039` nats**.
- **Cross-loop re-routing kill-switch passed:** Locking tokens to their Lap-1 experts degraded `R = 6` loss by **`+0.0239` nats** across every domain (`41.3%` of tokens switch top-2 experts between Lap 1 and Lap 2; zero dead experts, load entropy `0.9966–0.9995`).
- **Lossless self-speculative drafting:** `R = 1` draft verified at `R = 6` achieved **`52.4%`** acceptance (**`3.05` tokens/verify**) with exact greedy parity.
- **Custom Blackwell (`sm_120`) `micro_moe_decode_v2` kernel:** **`20.36×`** faster than eager / **`15.48×`** faster than `torch.compile` (`3.64 µs/call`, `516.3 GB/s`), lifting end-to-end `B=1` `R=6` decode to **`192 tok/s`** (`1.40×` E2E speedup, `0` memcheck errors).

---

## Quickstart Commands

```bash
# 1. Run unit tests (params, causality, KV parity, self-speculation, routing kill-switch)
uv run python -m pytest -v models/shrew16/tests/

# 2. Pre-run GPU VRAM & throughput gate (20 full R=8 updates + decode latency sweep)
uv run python -m models.shrew16.bench

# 3. 10% pilot (~10 min on RTX 5070 Ti, reuses loop30 shards)
uv run python -m models.shrew16.train --stage shrew16 --pilot-scale 0.1

# 4. Full 1B Shrew-16M vs. FLOP-matched dense controls
uv run python -m models.shrew16.train --stage shrew16
uv run python -m models.shrew16.train --stage ctrl_dense_loop
uv run python -m models.shrew16.train --stage ctrl_dense_1pass

# 5. Depth sweep (R=1..12), frozen-loop-1 routing kill-switch, shared-KV, & self-speculation eval
uv run python -m models.shrew16.eval \
  --ckpt runs/shrew16/shrew16_1B/ckpt_final.pt \
  --tokenizer "$HULA_DATA_DIR/loop30_tokenizer/tokenizer.json" \
  --data-dir "$HULA_DATA_DIR/loop30_shards" \
  --passes 1 2 4 6 8 12
```

---

## Files in This Directory

- `config.py` — Exact parameter/KV/FLOP math, stochastic depth curriculum, and `shrew16` / `ctrl_dense_loop` / `ctrl_dense_1pass` presets
- `model.py` — `ConvexAnchorGate`, `MicroMoEFFN`, `Shrew16KVCache` (`per_loop` & `loop1_shared`), and `Shrew16Transformer`
- `train.py` — Stochastic-depth + dual-exit trainer with aux-loss-free pooled load balancing and live switch-rate telemetry
- `eval.py` — Depth extrapolation sweep, frozen-loop-1 routing ablation, shared-KV ablation, and lossless self-speculative decoder
- `bench.py` — Pre-run 20-update `R=8` VRAM gate and batch-1 decode latency benchmark
- `tests/` — Pytest suite verifying exact parameter counts, strict causality, KV parity, self-speculation, and routing mechanics

**Further reading:** [docs/model_concepts/routeloop16_concept.md](../../docs/model_concepts/routeloop16_concept.md)
