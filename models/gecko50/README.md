# Gecko-50M (`gecko50`)

<p align="center">
  <img src="assets/gecko50.jpg" alt="Gecko-50M Mascot" width="640" />
</p>

> **The short version:** Gecko-50M is a **49.2M-parameter** language model that gets the depth of a **14-layer** brain while only storing **8 layers** of weights — simply by running its 6-layer middle section **twice** with zero gates, zero routing, and zero extra tricks.

---

## How Gecko-50M Works (In Plain English)

A normal transformer reads your text once from bottom to top, using a brand-new set of weights at every layer. **Gecko-50M** asks the simplest possible looping question:

> *What if we keep the entry and exit layers unique, and just send the model's thoughts through the exact same 6 middle layers a second time?*

No fancy gating networks, no sparse experts, no custom attention masks — just clean, standard causal FlashAttention repeated across depth:

```text
  Tokens (up to 1,024)
         │
         ▼
  ┌─────────────────────────┐
  │  Tied Token Embeddings  │   16,384 vocab × 640 width
  └───────────┬─────────────┘
              ▼
  ┌─────────────────────────┐
  │     Stem Block (×1)     │   Reads raw tokens & local syntax
  └───────────┬─────────────┘
              │
              ▼
       ╭──────┴──────────────────────────╮
       │                                 │  Loop back for Pass 2
       ▼                                 │  (same weights, same norms,
  ┌─────────────────────────┐            │   same RoPE token positions)
  │   Shared Core (6 blks)  │────────────╯
  │  10Q / 10KV MHA (d=64)  │   • 1 pass  →  8 executed layers (fast)
  │  SwiGLU FFN (w=1,664)   │   • 2 passes → 14 executed layers (primary)
  └───────────┬─────────────┘   • 3 passes → 20 executed layers (test-time stretch!)
              │
              ▼
  ┌─────────────────────────┐
  │    Output Block (×1)    │   Translates thoughts back to word space
  └───────────┬─────────────┘
              ▼
  ┌─────────────────────────┐
  │ Final RMSNorm + LM Head │   Shares weights with input embeddings
  └───────────┬─────────────┘
              ▼
         Next Token
```

### Why It's Built This Way
1. **Separate front and back doors:** The **Stem** translates raw tokens into internal features, and the **Output** translates finished thoughts back into vocabulary probabilities. Keeping them separate lets the **6-block Shared Core** focus purely on thinking and refining representations.
2. **Every pass talks across the whole sentence:** On Pass 2, every token runs full causal attention over Pass 2's refined states from earlier tokens — not just its own isolated hidden vector.
3. **One checkpoint, multiple speeds:** Because Gecko trains with both 1 pass and 2 passes, the *exact same saved checkpoint* can run in fast **1-pass mode** (8 layers), full **2-pass mode** (14 layers), or even **3-pass extrapolation mode** (20 layers) at inference time.

---

## How It Trains (The 1 → 1/2 → 2 Curriculum)

Instead of always paying for 2 passes from step 0, Gecko eases into looping over **1B tokens** (~1.6–1.8 hours on a single RTX 5070 Ti):

```text
  0M            100M                                        900M         1,000M tokens
  ├──────────────┼───────────────────────────────────────────┼──────────────┤
  │  1 pass only │    50/50 random coin flip: 1 or 2 passes  │ 2 passes only│
  │  (8 layers)  │     (sampled once per optimizer step)     │ (14 layers)  │
  └──────────────┴───────────────────────────────────────────┴──────────────┘
  Avg executed depth = 11.0 layers  →  saves ~21% compute vs. always running 2 passes
```

### What It Reads (5-Domain Pretraining Mix)
Gecko trains on a stratified 5-domain blend designed to test both everyday fluency and multi-hop logic:

| Domain | Share | Why it's in the mix |
| --- | ---: | --- |
| **English prose** (`FineWeb-Edu`) | `54.7%` | Core language fluency and world structure |
| **Multi-language code** (`algebraic-stack` + OSS) | `20.3%` | Structured syntax, scope tracking, and symbols |
| **Math & algorithmic synth** (`OpenWebMath` + `hula-synth`) | `14.1%` | Step-by-step math, counters, and pointer chasing |
| **PrOntoQA logic pairs** (`75%` CoT / `25%` direct) | `6.25%` | Counterfactual logic puzzles — the `<|direct|>` slice forces silent multi-hop deduction inside Pass 1 → Pass 2 |
| **Permissive Lua code & docs** (`lua_corpus`) | `4.7%` | Clean Lua 5.4 fluency right out of pretraining |

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `49,162,880` (`~94 MiB` in BF16; `750 MiB` FP32 weights + grads + AdamW) |
| **Architecture** | `1` stem + `6` shared core × `{1, 2}` + `1` output (`d=640`, `10×64` MHA, SwiGLU `1,664`) |
| **Context & vocab** | `1,024` tokens, `16,384` byte-level BPE (single-digit isolated + PrOntoQA special tokens) |
| **KV cache (`B=1, T=1024`, BF16)** | `20.0 MiB` (1-pass, 8 banks) · `35.0 MiB` (2-pass, 14 banks) |
| **FLOP-matched control** | `ctrl_nonlooped`: identical `49.16M` 8-block model trained for `1.303B` tokens (`425.2 PF` exact match) |

---

## Experimental Results (1B Looped vs. FLOP-Matched 1.303B Control)

Full report: [docs/gecko50_results.md](../../docs/gecko50_results.md)

| Metric | `gecko50_1B` (`p=1`) | `gecko50_1B` (`p=2`) | `gecko50_1B` (`p=3`) | `ctrl_nonlooped_1303M` (`p=1`) |
| --- | ---: | ---: | ---: | ---: |
| **Training FLOPs / Wall time** | — | `426.0 PF` (`1h 53m`) | — | `425.2 PF` (`1h 51m`) |
| **Overall `val_loss`** | `2.7527` | `2.7118` (`-0.0410`) | `2.7330` | **`2.6809`** |
| `prose` / `code` / `lua` / `math` | `3.401` / `1.460` / `1.416` / `2.832` | `3.353` / `1.430` / `1.390` / `2.789` | `3.378` / `1.450` / `1.417` / `2.813` | **`3.310` / `1.400` / `1.349` / `2.751`** |
| `prontoqa` val loss | `2.1051` | `2.0854` | **`2.0647`** | `2.1813` |
| PrOntoQA `dev` / `test_in_range` (reason pair) | `99.0%` / `3.0%` | `98.0%` / `9.0%` | `98.0%` / `10.0%` | `92.0%` / **`14.0%`** |
| Synth `val_id` / `val_ood` / `pointer_grid` EM | `12.9%` / **`10.4%`** / `18.0%` | `14.4%` / `9.8%` / `16.0%` | `12.4%` / `9.8%` / `13.3%` | **`17.5%`** / `9.8%` / **`18.7%`** |

**Takeaway:** Pass 2 reliably improves over Pass 1 inside `gecko50_1B` (`-0.0410` val loss, `3×` jump on `test_in_range`), and Gecko slightly led token-for-token at `500M–750M` tokens. However, at an exact FLOP match (`425 PF`), spending those extra FLOPs on `+303M` more tokens in the non-looped control beat undifferentiated 2-pass weight tying on overall LM loss (`2.6809` vs `2.7118`) and most reasoning benchmarks.

---

## Quickstart Commands

```bash
# 1. Run unit tests (exact params, strict causality, KV cache parity, curriculum)
uv run python -m pytest -v models/gecko50/tests/

# 2. Mandatory pre-run RTX 5070 Ti VRAM & throughput gate (20 full 2-pass updates)
uv run python -m models.gecko50.bench

# 3. 10% pilot (~10 min each on RTX 5070 Ti)
uv run python -m models.gecko50.train --stage gecko50 --pilot-scale 0.1
uv run python -m models.gecko50.train --stage ctrl_nonlooped --pilot-scale 0.1

# 4. Full 1B run vs. FLOP-matched 1.303B non-looped control
uv run python -m models.gecko50.train --stage gecko50
uv run python -m models.gecko50.train --stage ctrl_nonlooped

# 5. Evaluate 1-pass vs 2-pass vs 3-pass (OOD depth) on val, PrOntoQA pairs, and synth
uv run python -m models.gecko50.eval \
  --ckpt runs/gecko50/gecko50_1B/ckpt_final.pt \
  --tokenizer /home/nsledgianowski/Projects/trainingdata/gecko50_tokenizer/tokenizer.json \
  --passes 1 2 3
```

---

## Files in This Directory

- `config.py` — Exact dimensions, parameter/FLOP calculators, and `gecko50` / `ctrl_nonlooped` presets
- `model.py` — `Gecko50Transformer`, `Gecko50KVCache`, and Pass-2 hidden-state refinement diagnostics
- `train.py` — Curriculum trainer with live Pass-1 vs Pass-2 validation tracking
- `eval.py` — Multi-pass evaluation across 5 domains, PrOntoQA counterfactual pairs, and pointer chasing
- `bench.py` — Pre-run 20-update VRAM/throughput gate and batch-1 decode latency benchmark
- `tests/` — Pytest suite verifying parameter count, causality, KV equivalence, and curriculum

**Further reading:** [LOOP50_TRAINING_PLAN.md](../../LOOP50_TRAINING_PLAN.md) · [docs/model_concepts/loop50_concept.md](../../docs/model_concepts/loop50_concept.md)
