# Project Hula — Spectral Grafting Complete Research Report

**A comprehensive single-file synthesis of all seven experimental phases (`December 2026 – January 2027`) investigating closed-form spectral grafting into tiny (`16.6M–50.5M`), custom-tokenizer (`8,192`-vocab), strictly tied-embedding transformers — from Step-0 ("from zero") compilation through `374M`-token pretraining, multi-seed confirmation, SFT anti-forgetting, and looped recurrence.**

---

## Executive Summary

Project Hula set out to answer two fundamental questions:
1. **Training Acceleration & Downstream Capability:** Can we compile representational geometry and layer-by-layer functional trajectories from external multi-billion-parameter LLMs (`SmolLM3-3B-Base`, `Gemma-4-E2B`, `Qwen3.5-4B`) into tiny custom-tokenizer Hula models at Step 0 — with **zero architectural changes, zero extra parameters, and zero inference overhead** — to accelerate pretraining, improve executable code accuracy, and stabilize fine-tuning?
2. **Pure Zero-Training ("From Zero") Performance:** If we remove training-headroom constraints and compile **100% of a model's weights in closed form (0 gradient steps)** across our diverse 8-architecture model zoo, how strong are these models immediately out of the compiler?

Across **7 experimental phases and 13 audited campaigns** (~`5` H100-hours + `1` RTX 5070 Ti day total compute), we found **six headline results**:

1. **Multi-Seed Confirmed Pretraining & Lua Execution Gains (`G_v3_best` & `G_v2_wide` on `Loop30` `29.4M`):**
   - At **100M tokens** (seed `1729`), `G_v2_wide_rsmuon` beat matched Scratch NorMuon (`S_rsmuon`) by **`+4.02%` Prose+Lua BPB** (`1.27×` iso-BPB speedup; **`2.51×` vs Scratch AdamW**), beat 384-dim Emb-Only NorMuon (`E384`) by **`+1.92%`**, and beat its exact shuffled control by **`+4.78%`**.
   - At **300M tokens across two independent seeds (`1729` & `1730`)**, full-body Stage-0 held **`+3.18%`** (seed `1729`, `G_v2_wide`) and **`+2.48%`** (seed `1730`, **`G_v3_best`**, 95% CI `[+1.94, +3.15]`) Prose+Lua BPB over Scratch NorMuon while **re-expanding its lead during WSD cooldown**, lifting exact-match Lua 5.4 execution by **`+52%–+60%` relative** (`lua1200`: `105 vs 69` on `1729`, `93 vs 58` on `1730`; pre-registered `1,086`-pair disjoint gate vs `E384`: **`+1.56 pp [+0.65, +2.58]`**), and unlocking genuine **multi-hop pointer chasing** (`21 vs 2` Scratch / `6` Emb-Only on `1729`; **`19 vs 7` `G_v2_wide`** on `1730` via `G_v3`'s closed-form asymmetric induction heads, `+1.00 pp [+0.25, +1.83]`).
2. **Catastrophic Forgetting Cut by `2.3×–4.1×` Under Drop-In Plain AdamW SFT:**
   - Under 500 steps of answer-only reasoning/Lua SFT (`bridge_220k`), converged `G` checkpoints needed **zero custom optimizer code** (plain AdamW, `<0.001` rail drift) and drifted only **`+9.5%–+12.5%`** in Prose+Lua BPB versus **`+29.0%–+39.3%`** for Scratch and **`+39.6%`** for `E384` (a **`+20.2%` to `+23.3%` post-SFT Prose+Lua BPB win!**), while simultaneously achieving the **highest held-out SFT task accuracy** (`bridge_val` `16.6%–17.2%` vs `13.6%` S; `bool_expr_tree` `59%–65%` vs `49%–54%`) and retaining **`>2×` post-SFT Lua execution**.
   - Even our strongest rail-free embedding-only baseline (`E512_dual_emb`, filling all 512 columns) still collapsed **`5×–10×` worse under SFT (`+16.9%` vs `+1.6%–+3.5%` at 100M)** — proving the anti-forgetting anchor comes specifically from the compiled transformer body.
3. **Mechanistic Proof of *Why* Stage-0 Works (Dual-Organ Co-Adaptation & `H_0 → H_L` Functional Anchor):**
   - Fixing v1's 220× readout bottleneck (`KO_free = 1.02×` → balanced `8.45× / 7.49×`) cut structural drag `10×` (`-7.75% → -0.80%`) and kept `SpineCos = +0.44` permanently integrated through `374M` tokens and SFT.
   - Holding endpoints bit-for-bit identical, intermediate-layer shuffled (`G_same_tok_shuf`) and linear-interpolation (`G_lin_interp`) controls matched `G_v2_wide` on 100M BPB and SFT stability — proving that **compiling a working Step-0 end-to-end `H_0 → H_L` body with equalized dual-organ readout** drives the core pretraining & anti-forgetting anchor, while true donor trajectories and induction heads specifically drive `eff_rank` and multi-hop pointer chasing (`19 vs 7`).
4. **`2.75×` Stronger Recurrence Utilization in Loop30 Stage 2:**
   - Continuing saved 300M checkpoints into Loop30 `two_pass_gated` (`50M` unseen tokens), `G` opened its Pass-2 gates widest and extracted **`+1.46%` causal BPB lift from Pass 2** vs `+0.77%` (`E384`) and `+0.53%` (`S`), and was the only arm where Pass 2 positively lifted Lua execution.
5. **Zero-Training ("From Zero") Models Reached `11.54M` Scratch-Token Equivalence at Step 0 Across an 8-Model Zoo:**
   - Compiling 100% of weights with zero gradient steps pushed **`ProbeLoop-50M` (`2.2004` BPB, `11.54M` scratch eq, `21.8%` Lua Top-1 / `44.2%` Top-5)**, **`Loop30` (`2.2685`, `9.87M` eq)**, and **`Chameleon-38M` (`2.2980`, `9.15M` eq)** far past the `190K`-token `Emp_2gram` ceiling (`2.7154` BPB) — generating valid Step-0 Lua syntax (`end\nfunction get(t) return true end`) with zero training.
   - **6 of 8 architectures beat `Emp_2gram`**, **spectral compilation obliterated native `Gemma-4-E2B` Layer-0 raw weight copying (`F`) by `-0.92` to `-1.47` BPB**, and **`Chameleon-38M`'s `K = 6` Chebyshev weight manifold passed every causal control on identical Step-0 weights** (`L=6 normal` `3.079` beating `L=0` `3.669`, separately compiled `L=0` `3.132`, `reverse_tau` `3.402`, and `basis0_only` `5.146`).
6. **Cross-Tokenizer Lag — Not Model Compression — Is the #1 Barrier for External Donors:**
   - Across all 8 zoo models at Step 0, a single `50M` exact-`8,192`-vocab Hula-1B teacher beat a `3B–4B` cross-lab ensemble (`60×–180×` larger) by **`-0.31` to `-0.68` BPB**, pinpointing causal byte-boundary lag across mismatched tokenizers as the exact bottleneck to solve next.

---

### Master Chronological Map of All 7 Experimental Phases

| Phase | Campaign | Recipient(s) | Training Horizon | Primary Finding | Decision / Outcome |
|---|---|---|---:|---|---|
| **1A** | External embedding rotations (`Qwen`, `Nemotron`, `Inkling`) | 4× frozen 1B Hula models | `0` (post-hoc) | `71–84%` token retrieval; all `12/12` beat shuffle, **`0/12` beat untouched checkpoint** (`+0.17–5.74%` PPL) | **Stop post-hoc edits.** Graft at Step 0 before co-adaptation locks in. |
| **1B** | Raptor M5 9→6 cycle linear pool compression | `Mantis-Raptor` (`50.1M`) | `0` (post-hoc) | Cut pool MSE `85.2%` at `160.3 tok/s`, but solved `42/200` long pairs vs `40/200` shuffled (`83/200` 9-cycle) | **Stop.** Linear shortcuts miss multi-hop iterative computation. |
| **1C** | Initial 3-donor Hula front-end screen | `Kestrel-25M` (`25.2M`) | `100M` | `Raptor`-alone beat scratch (`1.1100` vs `1.1199`); 3-donor missed 80M target (`1.181` vs `1.160`) | Separate embeddings from front-end; test external donors at Step 0. |
| **2A** | External single-donor shorter-schedule & spectrum controls | `Kestrel-25M` (`25.2M`) | `80M–100M` | **90M Qwen-128 beat 100M scratch** (`+1.52%` overall, `+1.01%` Prose+Lua); `Spec` recovered only `14%` of Prose+Lua | True token semantics matter; replicate 90M on fresh seeds. |
| **2B** | Donor width (`128/512`) & Gemma FFN sweeps (`Qwen`, `Gemma`) | `Kestrel-25M` (`25.2M`) | `100M` | `512d` beat `128d` on Prose+Lua for both donors (`+3.07–3.22%`); isolated Gemma FFN win came from PrOntoQA text | Wider embeddings help Prose+Lua; isolated FFN didn't beat shuffle on Prose+Lua. |
| **2C** | 300M single-donor persistence screen (`Qwen 128d`) | `Kestrel-50M` (`50.5M`) | `300M` | `+4.51%` overall (`+1.57%` Prose+Lua), but Lua exec trailed (`71/600` vs `82/600`, CI `[-4.33, +0.83] pp`) | Embedding-only BPB gains do not guarantee executable code lift. |
| **2D** | Retrospective PrOntoQA Metric Audit (`19` runs) | `Kestrel-25M` (`25.2M`) | `100M` | All `105/105` frozen PrOntoQA docs ended in `True`; balanced accuracy `~50%` across all arms (`0.82` answer bits) | **Adopted `recipient_eval.py`:** lead with **Prose+Lua BPB** & **`wloss_no_pqa`**. |
| **3** | Tied Stage-0 v1 (`b0=22.6`, `fn_free=0.05`) + `RailSafeNorMuon` | `Loop30` Stage 1 (`29.4M`) | `100M` | Beat shuffled `Gs` by `+7.52%` & `G_adamw` by `+14.49%`, but only `+0.35%` vs `S_rsmuon` (`KO_free = 1.02×`) | **Diagnosed exact drag:** 220× readout bottleneck + `b0 = 22.6` damping (`-7.75%`). |
| **4A** | Tied Stage-0 v2 (`G_v2_wide_rsmuon`: `fn=1.0`, `b0=5.0`, 384d wide) | `Loop30` Stage 1 (`29.4M`) | `100M` | **`+4.02%`** P+L vs `S_rsmuon` (`2.51×` vs `S_adamw`), **`+1.92%`** vs `E384`, **`+4.78%`** vs `Gs_v2` | **Breakthrough:** shuffled drag `-7.75% → -0.80%`; 50/50 KO (`8.45×/7.49×`). |
| **4B** | 300M Persistence & Exact-Match Lua Execution (seed `1729`) | `Loop30` Stage 1 (`29.4M`) | `300M` | **`+3.18%`** P+L vs `S`, **`+0.91%`** vs `E384`, **Lua `48/600` vs `30/600` (`+60%` rel, CI `[+1.17, +4.83]`)** | **Confirmed at 3× budget:** lead re-expanded during WSD cooldown. |
| **5** | 300M Follow-Up: Disjoint `lua1200`, Pointer Stress, SFT & Stage-2 | Saved 300M `S`, `E384`, `G` | `+0M` / SFT / `+50–74M` | Primary Lua **`+1.56 pp`** vs `E`; ptr `21 vs 6/2`; **SFT `+20.2%` P+L vs `E` (`3.2×` less forgetting)**; Pass-2 **`2.75×`** lift | **Drop-in AdamW SFT anti-forgetting breakthrough;** audited finite-generator `lua_key` overlap. |
| **6** | Stage-0 v3 Campaign: 8-arm mechanism (`1729`) + fresh-seed 300M (`1730`) | `Loop30` Stage 1 (`29.4M`) | `100M` + `300M` + SFT | **`G_v3_best`** replicated (`+2.48%` P+L, `93 vs 58` Lua, `4.1×` less SFT drift) & beat `G_v2` on ptr (`19 vs 7`) + SFT (`+0.76%`) | **Multi-seed replicated + new `G_v3` default;** proved `H_0→H_L` body drives anchor. |
| **7** | Zero-Training ("From Zero") Zoo across 8 Hula architectures | 8 Hula models (`16.6M–50.1M`) | **`0` (Step 0)** | **`ProbeLoop-50M` `2.200` BPB (`11.54M` eq)**, `Loop30` `2.269` (`9.87M`), `Chameleon` `2.298` (`9.15M`); `Gemma48` **`-1.47` vs raw `F`** | **Proved zero-step LM capability, Chebyshev causal depth, and tokenizer lag as #1 external bottleneck.** |

---

## 1. Methodology: How Tied Stage-0 Spectral Grafting Works

### The Core Engineering Constraint
Unlike standard open LLMs that use untied `128K–256K` embedding tables and `d_model = 2,048–4,096`, Project Hula models are tiny (`16.6M–50.5M` params), use a custom **`8,192`-vocab BPE tokenizer**, and enforce **strictly tied input/output embeddings** (`tok_emb == lm_head`). Adapting and extending [`danveloper/stage0-spectral-graft`](https://github.com/danveloper/stage0-spectral-graft) to this regime required solving four coupled problems:

1. **100% Cross-Tokenizer Vocabulary Coverage & Strict Causal Alignment:**
   - Every Hula token `v in [0, 8192)` is mapped to each external donor (`SmolLM3-3B-Base`, `Gemma-4-E2B`, `Qwen3.5-4B`) via exact UTF-8 byte match (~`7,768–7,825` tokens) plus subword-averaged donor embeddings for the remaining ~`360–416` pieces (`0` fallbacks).
   - For hidden-state trajectories on anchor passages, Phase 7 upgraded alignment to **strict prefix-only causal byte alignment (`future_peek_bytes = 0`)**: every Hula position `j` maps exclusively to the latest donor token whose byte end `<= hula_byte_end[j]`, eliminating the ~10% future-byte lookahead of nearest-character matching.
2. **Fit-Wide Generalized Procrustes Analysis (GPA):**
   - Multi-donor hidden states across incompatible widths (`2048`, `1536`, `2560`) and depths are interpolated onto a common depth grid (`n_grid = 8` for training init; `n_grid = 16` for Step-0 zoo) and rotationally aligned via orthogonal Procrustes into a single shared consensus trajectory (`73.54%` held-out shared variance across 3 distinct labs in v1–v3).
3. **Tied Residual-Stream Partitioning (`dual_tied` vs `shared_tied`):**
   - For **pretraining initialization (`v2`/`v3`)**, leaving ample free capacity is essential (`dual_tied` at `rank = 96`, `62%` free complement):
     ```text
     d_model = 512 columns of strictly tied tok_emb [8192, 512] (Training-Init v2/v3):
     ┌──────────────┬───────────────┬───────────────────────────────────┬──────┬──────┐
     │  [0 : 96)    │  [96 : 192)   │            [192 : 510)            │ 510  │ 511  │
     │ Input Spine  │ Readout Head  │     318 Free Complement Dims      │ Bias │ Rail │
     │  (tok_emb_u) │  (lm_head_u)  │ [192:480): row-normed GPA [96:384)│ logP │ b0=5 │
     └──────────────┴───────────────┴───────────────────────────────────┴──────┴──────┘
     ```
   - For **pure Step-0 zero-training (`Phase 7`)**, we eliminate training headroom and compile `95–99%` of width — discovering that **`shared_tied` / `joint_shared_tied`** (reusing all `r = 480–512` columns for both input and readout) doubles effective rank and slashes Step-0 BPB by `-0.09` to `-0.55` BPB compared to `dual_tied`.
4. **Closed-Form Block Compilation & `RailSafeNorMuonAdamW`:**
   - **Attention (`wq, wk, wv, wo`):** Multi-horizon RoPE positional lookbacks (`delta = 1, 2, 4, 8, 16`) + closed-form asymmetric induction heads (`Q(u_t) · K(u_{s-1})`, placed in the NoPE half on 50% Partial-RoPE Trapdoor models) + closed-form FP64 ridge `wv, wo`.
   - **SwiGLU / MoE / Chebyshev Blocks:** Linear-transport paired channels + SVD bilinear channels + 3-scale spherical k-means prototypes (up to `100%` of `d_ff`) solved with **passage-safe contiguous-block CV** FP64 ridge regression (`fit_ridge_auto`). For MoE cores, k-means clusters transitions into `E` experts with centroid routers; for `Chameleon-38M`, closed-form Chebyshev least squares (`W_basis = pinv(C) W*`) packs an `L`-layer trajectory into `K = 6` basis blocks.
   - **Optimizer (`RailSafeNorMuonAdamW`):** Standard AdamW failed on tied Stage-0 (`-8.27%`) because ballast-rail gradients hijacked clipping, and vanilla Muon exploded Step-1 loss (`4.47 → 7.63`) by bleeding rail energy across Newton-Schulz orthogonalization. `RailSafeNorMuonAdamW` slices off rails (`510:512`) before Newton-Schulz, applies NorMuon per-row variance normalization, freezes `b0` (`0.00000` drift through 300M tokens), scales rail-input AdamW LR by `1/(2√d)`, and warms up the grafted spine slice.

### Falsification-First Evaluation Protocol (`recipient_eval.py`)
Every experiment obeys strict controls: matched data cursors (`cursor_hash`), matched random seeds, fit-only calibration (zero train/val leakage), and mandatory baselines (**Scratch**, **Embedding-Only**, **Length-Matched Shuffled / Spectrum Controls**, and fit-only **`Emp_1gram`/`Emp_2gram`** at Step 0). Following our Phase-2 PrOntoQA audit, our primary promotion metrics are **pooled unseen Prose+Lua BPB** (`55,419` bytes), **`wloss_no_pqa`** (broad weighted validation loss excluding PrOntoQA), **Reserved BPB** (`137` docs), **exact-match Lua 5.4 WASM execution** (`lua600`, `lua1200`, `ptr_stress` with paired 95% bootstrap CIs), and **588-pair balanced PrOntoQA reasoning accuracy**, paired with mechanistic diagnostics: **`SpineCos`** (cosine retention to donor trajectory), **`eff_rank`**, and **Dual-Organ Knockout** (`del_spine` vs `del_free` perplexity multipliers).

---

## 2. Phase 1: Post-Hoc Edits & Cycle Compression (Why Grafting Must Happen at Step 0)

Before designing Step-0 compilers, we tested whether spectral maps could edit **already-trained, frozen 1B checkpoints** without retraining. Both tests gave crisp negative answers that shaped the entire rest of the program.

### 2.1 External Embedding Rotations into 4 Frozen 1B Hula Models
We matched `6,850` byte-exact tokens across three external 4B-class donors (`Qwen3.5-4B`, `Nemotron-3-Nano-4B`, `Inkling-2-Mini`), fit ridge projections on `5,480` tokens, and rotated `1,370` held-out rows in four frozen 1B checkpoints (`Mantis Raptor`, `Prime`, `Hive`, `Kestrel-50M`) by `0.10` and `0.02` radians:
- **Strong cross-lab geometric alignment:** External donors retrieved the exact held-out Hula token among `1,370` candidates at **`70.9%` (Qwen), `83.4%` (Nemotron), and `83.5%` (Inkling)** vs `29.7%` for spelling features alone and `<0.1%` shuffled (`mean cosine = 0.412–0.431`).
- **Zero immediate loss gain on frozen recipients:** Every one of the `12/12` donor–recipient pairs beat its matched shuffle and spelling control, yet **`0/12` improved over the untouched checkpoint** (perplexity worsened `+4.66–5.74%` at `0.10` rad and `+0.17–0.27%` at `0.02` rad; an exploratory 28-prefix Python/Java follow-up had all 12 95% CIs spanning zero).
- **Verdict:** Converged networks lock embeddings tightly to downstream weights. **Graft at Step 0 so optimizer co-adaptation can use the donor geometry.**

### 2.2 Raptor M5 `9 → 6` Cycle Linear Pool Compression
We fit a rank-16 reduced-rank ridge correction (`16,384` weights) predicting `Mantis-Raptor` M5's 9-cycle pooled state from its 6-cycle state on `4,096` short-hop PrOntoQA pairs:
- Cut development pool MSE by **`85.2%`** (`0.11775 → 0.01747`) while retaining `98.4%` of 6-cycle decode speed (`160.3` vs `162.9 tok/s`, vs `124.1 tok/s` at 9 cycles).
- Yet on held-out 4–5-hop test chains, it solved only **`42/200` long pairs** versus **`40/200` for shuffled targets** (`+1.0 pp [-4.0, +6.0]`) and **`83/200` for true 9 cycles** (missing the pre-registered `59/200` gate).
- **Verdict:** Low-rank MSE reduction does not capture discrete multi-hop iterative computation.

### 2.3 Early Multi-Donor `Kestrel-25M` Front-End Pilot (`100M`)
Initializing `Kestrel-25M` (`25.2M`, seed `1729`) from frozen 1B Hula donors (`Prime`, `Hive`, `Raptor`), **`Raptor`-alone** beat Scratch (`1.11001` vs `1.11993` raw BPB) and led all deep-phase checkpoints (`66M–80M`), whereas a naive 3-donor front-end missed its 80M target (`1.18099` vs `1.15979` consensus-emb target). Because `Raptor`-alone combined embeddings with front-end weights, we decoupled embeddings from body layers in Phase 2.

---

## 3. Phase 2: External Embedding Initialization on Kestrel & The PrOntoQA Metric Audit

### 3.1 Shorter Schedules, Width Sweeps, and FFN Probes (`Kestrel-25M`, `80M–100M`)
Copying PCA-compressed byte-matched rows (`6,850` Qwen / `6,702` Gemma rows) directly into `Kestrel-25M`'s tied `tok_emb` at Step 0 produced real training speedups, while exposing two subtle confounders:

| Campaign (`Kestrel-25M`, Seed `1729`) | Arm | Budget | Overall BPB | Gain vs 100M Scratch | **Prose+Lua Gain** | PrOntoQA Text Gain | Lua Pairs (`600`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Shorter Schedules & Controls** | Scratch (`100M`) | 100M | `1.13460` | — | — | — | `5/600` |
| | Qwen 128 (`100M`) | 100M | **`1.09153`** | `+3.80%` | `+2.36%` | `+9.70%` | `1/600` |
| | **Qwen 128 (`90M` finished)** | **90M** | **`1.11739`** | **`+1.52%`** | **`+1.01%`** | `+3.5%` | — |
| | Qwen 128 (`80M` finished) | 80M | `1.14174` | `-0.63%` | `-0.16%` | — | — |
| | Random-Direction Spectrum (`Spec`, `100M`) | 100M | `1.1094` | `+2.22%` *(58% of Q128)* | **`+0.34%` *(only 14%!)* ** | **`+9.9%`** | — |
| **Width Scaling (`128 → 512`)** | **Qwen 512 (`100M`)** | 100M | `1.11088` | `+2.09%` | **`+3.22%`** | `-2.55%` | `8/600` |
| | Gemma-4-E2B 128 (`100M`) | 100M | `1.12599` | `+0.76%` | `+2.37%` | `-5.89%` | — |
| | **Gemma-4-E2B 512 (`100M`)** | 100M | **`1.10706`** | `+2.43%` | **`+3.07%`** | `-0.23%` | `6/600` |
| **Isolated Gemma FFN Projection** | Gemma 512 + Prelude & Sync FFN (`GPS`) | 100M | **`1.08806`** | `+4.10%` | `+2.90%` *(`1.1944`)* | **`+9.07%`** | `9/600` |
| | Gemma 512 + Shuffled FFN (`GPSs`) | 100M | `1.10209` | `+2.87%` | **`+3.72%` *(`1.1843`)*** | `-0.65%` | **`14/600`** |

### 3.2 300M Persistence on `Kestrel-50M` (`50.5M`, Seed `1730`)
On a `300M`-token schedule (`Kestrel-50M`), Qwen-128 lowered overall BPB by **`+4.51%`** (`+4.12%` reserved) and Prose+Lua BPB by **`+1.57%`**. However, **exact-match Lua execution trailed scratch (`71/600` vs `82/600`, 95% CI `[-4.33, +0.83] pp`)**, demonstrating that small single-donor embedding BPB lifts did not guarantee executable code gains.

### 3.3 The PrOntoQA Metric Audit (A Pivotal Methodological Catch)
Auditing all 19 `Kestrel-25M` runs revealed why `Q128`, `Spec`, and `GPS` looked artificially dominant on legacy overall BPB:
- The frozen BPB sampler read only `twin_a`, where **all `105/105` PrOntoQA documents ended in `Answer: True`** and accounted for **`25.76%` of total scored bytes**.
- Rescoring all `588` balanced counterfactual pairs (`1,176` docs) showed **every model sat at `~50%` chance accuracy** (`49.91%–50.17%`), choosing the same first token on `566–581` of `588` pairs. `Q128` saved `24,627` bits on repetitive premises over `Q512` while differing by just **`0.82` bits total** on the actual binary answers!
- Removing PrOntoQA cleanly revealed the real physics: (1) **`512d` beat `128d`** for both Qwen and Gemma on Prose+Lua (`+3.07–3.22%`), (2) the random-direction spectrum control (`Spec`) recovered **only `14%`** of Qwen-128's Prose+Lua gain (confirming genuine semantic transfer!), and (3) **90M Qwen-128 still beat 100M Scratch (`+1.01%` Prose+Lua)**. From Phase 3 onward, every Hula campaign adopted `recipient_eval.py` (leading with **Prose+Lua BPB** and **`wloss_no_pqa`**).

---

## 4. Phases 3 & 4: Full-Body Tied Stage-0 on `Loop30` (`v1 → v2 → 300M`)

Moving from partial embedding copies to **full 8-layer closed-form cross-lab Stage-0 compilation** (`SmolLM3-3B-Base` + `Gemma-4-E2B` + `Qwen3.5-4B`, `100%` vocab coverage, `Loop30` Stage 1 `29,368,832` exact params) yielded our central breakthrough — after a crucial diagnostic turnaround between v1 and v2.

### 4.1 v1 Diagnosis → v2 Breakthrough (`100M` Tokens, Seed `1729`)

In **v1** (`6` arms, `0.50` H100-hr), `G_rsmuon` proved massive genuine functional transfer (**`+7.52%`** over shuffled `Gs_rsmuon`, **`+11.64%`** over Scratch NorMuon at 20M, and **`+14.49%`** rescuing broken `G_adamw`), yet only edged `S_rsmuon` by `+0.35%` at 100M. **Dual-Organ Knockout** exposed the exact cause: v1 initialized `final_norm[free] = 0.05` vs `final_norm[readout] > 2.0`, creating a **220× readout bottleneck** that unplugged all 318 free dims (`KO_free = 1.02×` vs `13.59×` scratch), while `b0 = 22.63` damped activations across RMSNorm — imposing a **`-7.75%` structural handicap** (`Gs_rsmuon` vs `S_rsmuon`).

**Stage-0 v2 (`G_v2_wide_rsmuon`)** fixed all four issues simultaneously:
1. **Equalized `final_norm` (`1.00 / 1.00`)** via pre-estimated Layer-7 RMS and `dial_emb_std = 0.05`.
2. **Low-ballast rail (`b0 = 5.0`, `univ_scale = 1 → 4`)** eliminating RMSNorm suppression.
3. **Live free-complement body init (`free_out_std = 0.005`)** waking up all ~1,000 unused SwiGLU channels on Step 1.
4. **Wide orthogonal consensus free embeddings (`[192:480)` filled with row-normalized GPA `[96:384)`)** giving both organs a 384-dim semantic prior with zero Step-0 logit bias.

That cut shuffled structural drag nearly **10× (`-7.75% → -0.80%`)**, restored balanced 50/50 dual-organ knockout (`8.45× / 7.49×`), pushed `eff_rank` above scratch (`149.1` vs `142.6`), and unlocked a clean win over every baseline at 100M:

| Arm (`Loop30` 100M, Seed `1729`) | Prose+Lua BPB | `wloss_no_pqa` | Reserved BPB | Gain vs `S_rsmuon` | `SpineCos` | `eff_rank` | KO (`spine` / `free`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S_adamw` *(v1 Scratch AdamW)* | `1.34523` | `2.66408` | `1.24771` | `−8.01%` | `−0.009` | `128.1` | `2.12× / 15.10×` |
| `G_adamw` *(v1 Stage-0 + AdamW)* | `1.45649` | `2.91020` | `1.33489` | `−16.94%` | `+0.471` | `50.0` | `191.1× / 1.01×` |
| `S_rsmuon` *(v2 Scratch NorMuon)* | `1.24548` | `2.47723` | `1.18937` | — | `−0.000` | `142.6` | `2.11× / 14.06×` |
| `E384_rsmuon` *(384d Emb-Only)* | `1.21883` | `2.41485` | `1.16301` | `+2.14%` | `−0.010` | `154.4` | `11.56× / 5.64×` |
| `G_rsmuon` *(v1 Stage-0, `b0=22.6`)* | `1.24542` | `2.46932` | `1.13796` | `+0.35%` *(vs v1 S)* | `+0.403` | `120.8` | `347.7× /` **`1.02×`** |
| `Gs_rsmuon` *(v1 Shuffled)* | `1.34669` | `2.65647` | `1.25720` | **`−7.75%`** *(vs v1 S)* | `−0.004` | `85.1` | `249.3× / 1.13×` |
| `G_v2_rsmuon` *(v2 Stage-0)* | `1.20416` | `2.39344` | `1.12126` | **`+3.32%`** | **`+0.478`** | `117.2` | `21.46× / 5.15×` |
| **`G_v2_wide_rsmuon`** *(v2 + 384d)* | **`1.19545`** | **`2.37381`** | **`1.09670`** | **`+4.02%`** | **`+0.476`** | **`149.1`** | **`8.45× / 7.49×`** |
| `Gs_v2_wide_rsmuon` *(v2 Shuffled)* | `1.25546` | `2.48486` | `1.17530` | **`−0.80%`** | `+0.031` | `115.2` | `1.69× / 57.82×` |

- **Iso-BPB Speedups at 100M:** `G_v2_wide_rsmuon` matched 100M Scratch NorMuon Prose+Lua in **`78.9M` tokens (`1.27×`)** and matched 100M Scratch AdamW Prose+Lua in **`39.9M` tokens (`2.51×`)**!

### 4.2 300M Persistence & Exact-Match Lua Execution (`Seed 1729`)
Scaling to **`300,056,576` tokens** (`38m20s` on 1× H100), `G_v2_wide_rsmuon` held its lead across every non-PrOntoQA metric, **re-expanded its margin during WSD cooldown (`230M → 300M`: `+2.45% → +3.18%` vs `S`, `+0.28% → +0.91%` vs `E384`)**, and delivered a **`+60%` relative jump in exact-match Lua 5.4 execution**:

| Arm (`300M`, Seed `1729`) | Prose+Lua BPB | Prose / Lua | `wloss_no_pqa` | `lua600` (`side`) | `table_pointer` | `lua_builtins` | `SpineCos` | `eff_rank` | KO (`sp/fr`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `S_rsmuon` | `1.12420` | `1.248 / 0.934` | `2.22975` | `30/600` (`188`) | `2/100` | `14/100` | `−0.012` | `136.8` | `2.08× / 11.22×` |
| `E384_rsmuon` | `1.09845` | `1.224 / 0.905` | `2.17883` | `40/600` (`213`) | `1/100` | `21/100` | `−0.006` | `147.2` | `21.38× / 6.57×` |
| **`G_v2_wide_rsmuon`** | **`1.08841`** | **`1.216 / 0.892`** | **`2.16173`** | **`48/600` (`234`)** | **`9/100`** | **`25/100`** | **`+0.442`** | **`149.7`** | **`9.25× / 18.76×`** |

- **`G_v2_wide` vs `S_rsmuon` (`advance = True`):** `+3.18%` Prose+Lua `[+2.61, +3.90]`, `+3.05%` `wloss_no_pqa`, **`+3.00 pp` Lua execution `[+1.17, +4.83]` (`26` gained / `8` lost)**, crossing 300M Scratch Prose+Lua at `252.5M` (`1.19×`).
- **`G_v2_wide` vs `E384_rsmuon` (`advance = True`):** `+0.91%` Prose+Lua `[+0.39, +1.45]`, `+0.78%` `wloss_no_pqa`, `+1.33 pp` Lua (`48 vs 40`).

---

## 5. Phase 5: Disjoint Lua Transfer, Pointer Stress Test, SFT Anti-Forgetting & Stage-2 Plasticity

Forking the exact saved 300M checkpoints (`S_rsmuon`, `E384_rsmuon`, `G_v2_wide_rsmuon`, `40m11s` on 1× H100) tested four downstream capabilities:

### 5.1 Disjoint `1,200`-Pair Lua Confirmation & `1,200`-Pair Identical-First-Lookup Pointer Stress Test
- **`lua1200` Confirmation Panel (`2,400/2,400` Lua 5.4 WASM verified):** Passed the pre-registered `1,086`-pair primary gate (outside `substring` and `one_lookup_suffices`) against `E384` (**`+1.56 pp [+0.65, +2.58]`**, `41 vs 24`, `23/6` gained/lost) and `S` (`+1.29 pp [+0.09, +2.49]`). Full 1,200-pair score: **`105/1200` (`G`) vs `83/1200` (`E`, `+1.83 pp [0.58, 3.08]`) vs `69/1200` (`S`, `+3.00 pp [1.58, 4.42]`)**, led by `numeric_for` (`26 vs 13/13`), `table_pointer` (`10 vs 4/1`), and `lua_builtins` (`61 vs 58/42`).
- **Contamination Audit Caveat:** Scanning all `2,284,046` training Lua programs in `kestrel_v3` confirmed **`0/1200` exact code overlaps**, but uncovered variable-renamed (`lua_key`) structural saturation in small finite generator families (`100%` of `numeric_for`, `100%` of size 4–5 pointer permutations, `86.5%` of `local_functions`). On the **`661` strictly `lua_key`-novel pairs**, `G` still beat `S` (`54 vs 41`, `+1.97 pp [+0.45, +3.48]`) and edged `E` (`54 vs 51`). All three parents saw the exact same data stream — showing `G`'s advantage is genuine **identifier- and frame-invariant structural generalization**.
- **Identical-First-Lookup Pointer Stress Test (`1,200` newly generated pairs where any 1-hop heuristic scores `0/1200`):** **`G` solved `21/1200` vs `6/1200` (`E`, `+1.25 pp [+0.42, +2.17]`) and `2/1200` (`S`, `+1.58 pp [+0.83, +2.42]`)** (`2-hop: 16/400 vs 6/1`; `4-hop: 4/400 vs 0/1`), climbing to **`26/1200`** after Stage 2 vs `3–4/1200` for `S`/`E`. Mechanistically, `G`'s wrong answers on `last_pointer` landed on the exact 1-hop value `t[start_p]` `28.8%` of the time (`49.7%` on size 4–5, 2 hops) vs `5.5%` (`E`) and `1.2%` (`S`) — proving `G` genuinely built table-indexing circuits.

### 5.2 The SFT Anti-Forgetting & Plasticity Breakthrough (Drop-In Plain AdamW)
Training 500 steps of pure answer-only zero-CoT SFT (`16,000` paired `bridge_220k` examples, `0` eval overlap):

| Arm (500-Step SFT From 300M, Seed `1729`) | Optimizer | Post-SFT P+L (`Drift`) | Post-SFT Reserved | `bridge_val` Pair (`Item`) | `bool_expr` Pair | `lua1200` | `ptr_stress` | `SpineCos` | `eff_rank` | `rail_drift` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_sft_adamw` | Plain AdamW | `1.44966` (`+29.0%`) | `1.37834` | `13.6%` (`37.8%`) | `54.0%` | `35/1200` | `13/1200` | `−0.012` | `121.1` | — |
| `E384_sft_adamw` | Plain AdamW | `1.53379` (`+39.6%`) | `1.38434` | `14.4%` (`39.1%`) | `49.0%` | `46/1200` | `3/1200` | `−0.010` | `110.6` | — |
| **`G_sft_adamw`** | **Plain AdamW** | **`1.22401` (`+12.5%`)** | **`1.17363`** | `16.6%` (**`41.0%`**) | `59.0%` | **`79/1200`** | `22/1200` | **`+0.415`** | **`139.2`** | **`0.00093`** |
| **`G_sft_rail_safe`** | RailSafeAdamW | `1.29258` (`+18.8%`) | `1.21542` | **`17.2%`** (`40.7%`) | **`65.0%`** | `74/1200` | **`24/1200`** | `+0.410` | `137.2` | `0.00000` |

- **`G_sft_adamw` cut catastrophic forgetting by `2.3×` vs Scratch and `3.2×` vs `E384`** — beating `E384_sft_adamw` by **`+20.20%` Prose+Lua BPB `[+18.55, +21.81]`** (`+15.57%` vs `S`) — while winning held-out SFT task accuracy AND needing zero custom optimizer code (`rail_drift = 0.00093`). Meanwhile `E384` (embeddings only, no body spine) suffered the *worst* rank collapse (`147.2 → 110.6`) and forgetting (`+39.6%`).

### 5.3 FLOP-Matched Loop30 Stage-2 Recurrence (`50M` 2-Pass vs `73.6M` 1-Pass)
Continuing all three 300M parents on strictly unseen data past the 300M cursor (`1.472×` FLOP ratio):
- `G` preserved its full margin through `374M` tokens in both 1-pass (`1.07780` vs `1.08750` E / `1.11173` S; `lua1200` `106 vs 94/69`; **`ptr_stress` `26 vs 4/3`**) and 2-pass (`1.08473`, **`+3.28%` vs S**, **`+0.95%` vs E**).
- **Causal Pass-2 Ablation (`disable_p2`):** `G` opened its Pass-2 gates widest (`0.154–0.375` vs `0.004–0.295` S), extracted **`2.75×` larger Pass-2 BPB lift (`+1.46%` vs `+0.77%` E and `+0.53%` S)**, and was the **only** arm where Pass 2 positively helped Lua execution (`38 vs 34` `lua600`; `25 vs 23` `ptr_stress`). Still, at this short 50M conversion horizon, FLOP-matched 1-pass beat 2-pass across all three parents (`-0.64%` to `-0.88%`).

---

## 6. Phase 6: Stage-0 v3 Campaign — Cracking *Why* `G` Works & Fresh-Seed 300M Confirmation

A two-phase `1.99` H100-hour campaign (`~$8.00`) answered the two biggest open questions from Phases 4–5: *(a) what exact mechanism inside `G` causes its pretraining and SFT anti-forgetting advantage?* and *(b) do `G`'s 300M gains replicate on a brand-new random seed (`1730`) with an upgraded `G_v3` compiler?*

### 6.1 Phase 1 (`8` Arms × `100M` + 250-Step SFT, Seed `1729`) — Mechanism Controls & `E512_dual_emb`

| Arm (`100M`, Seed `1729`) | Step-0 P+L | **100M P+L** | `wloss_no_pqa` | Reserved | `lua12 / ptr` | `SpineCos` | `eff_rank` | KO (`sp/fr`) | **SFT250 P+L (`Drift`)** |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| `E512_dual_emb` *(all 512 cols, no rails)* | `3.713` | `1.20058` | `2.39192` | `1.12486` | `7 / 0` | `−0.006` | `162.9` | `8.3× / 8.5×` | `1.4037` (**`+16.9%`**) |
| `G_v2_wide` *(reference)* | `3.295` | `1.19274` | **`2.36872`** | `1.09890` | `7 /` **`5`** | `+0.468` | `141.9` | `8.7× / 7.2×` | `1.2271` (`+2.9%`) |
| `G_same_tok_shuf` *(91% mid-layer shuf)* | `3.283` | `1.19111` | `2.37026` | **`1.08401`** | `3 / 1` | `+0.464` | `145.6` | `10.8× / 7.7×` | `1.2290` (`+3.2%`) |
| `G_lin_interp` *(linear depth 1–7)* | `3.275` | `1.19439` | `2.37530` | `1.08783` | `8 / 1` | `+0.467` | `147.9` | `8.7× / 7.4×` | `1.2360` (`+3.5%`) |
| `G_unfreeze_20m` *(release `b0` at 20M)* | `3.295` | `1.19106` | `2.37200` | `1.10456` | `7 / 1` | **`+0.484`** | `143.0` | `6.2× / 4.5×` | **`1.2106` (`+1.6%`)** |
| `G_r128_dual` *(rank 128, 254 free)* | `3.324` | `1.19675` | `2.37279` | `1.09046` | `6 / 0` | `+0.437` | `145.1` | `17.8× / 3.7×` | `1.2301` (`+2.8%`) |
| `G_r160_shared` *(shared rank 160)* | `3.434` | `1.19103` | `2.37129` | `1.11536` | `6 / 0` | `+0.416` | `129.9` | `852× / 12.8×` | `1.2506` (`+5.0%`) |
| **`G_v3_attn_induct`** *(multi-horizon+induct)* | **`3.270`** | **`1.19103`** | `2.37123` | `1.09298` | **`8 / 3`** | `+0.469` | **`150.8`** | **`8.7× / 7.3×`** | `1.2293` (`+3.2%`) |

- **Three huge mechanistic findings:**
  1. **`E512_dual_emb` closed 85% of the pretraining BPB gap, yet STILL collapsed under SFT:** Even with all 512 tied columns initialized from 384d embeddings + 128d orthogonalized `lm_head` (`1.20058`), `G_v2_wide` and `G_v3_attn_induct` still beat it (`+0.80% [+0.31, +1.39]`, `advance = True`), and `E512` drifted **`+16.9%`** under SFT vs **`+1.6%–+3.5%`** for `G` (**`+12.4%–+13.8%` post-SFT BPB advantage for `G`**).
  2. **The Step-0 functional body (`H_0 → H_L`) — not exact intermediate layers — drives the core anchor:** Holding endpoints bit-for-bit identical, `G_same_tok_shuf` and `G_lin_interp` matched `G_v2_wide` on 100M BPB and SFT stability (`+3.2–3.5%`). True donor trajectories + induction heads specifically drove higher `eff_rank` (`150.8`) and pointer chasing (`5`/`3` vs `1`).
  3. **Training-init rank sweet spot is `rank = 96` (`dual_tied`):** Pushing training-init rank higher (`G_r128_dual` starved free KO `17.8×/3.7×`; `G_r160_shared` collapsed readout concentration to `KO = 852×` and worst `G` SFT drift `+5.0%`), whereas unfreezing `b0` at 20M cut SFT drift to `+1.6%`.

### 6.2 Phase 2 (`300M` + 500-Step SFT on Fresh Seed `1730`) — `G_v3_best` Confirmed as New Default

Promoting **`G_v3_best`** (multi-horizon `delta = 1, 2, 4, 8, 16` + closed-form asymmetric induction heads + `n_proto = 512`) to a brand-new random seed (`1730`, `49m51s` on 1× H100):

| Two-Seed `300M` Summary | Seed | `S_rsmuon` P+L | `G_v2_wide` P+L (`Gain`) | `G_v3_best` P+L (`Gain`) | `S → G` `lua1200` | `S → G` `ptr_stress` | `S → G` SFT500 Drift |
|---|---:|---:|---:|---:|---|---|---|
| **Original Seed** | `1729` | `1.12420` | `1.08841` (`+3.18%`) | — | `69 → 105` | `2 → 21` | `+29.0% → +12.5%` |
| **Fresh Confirmation Seed** | **`1730`** | `1.11885` | `1.09345` (`+2.27%`) | **`1.09110` (`+2.48%`)** | `58 → 89` (`v2`) / **`93` (`v3`)** | `5 → 7` (`v2`) / **`19` (`v3`)** | `+39.3% → +10.1%` (`v2`) / **`+9.5%` (`v3`)** |

- **`G_v3_best` vs `S_rsmuon` (`1730`, `advance = True`):** **`+2.48%` Prose+Lua `[+1.94, +3.15]`**, `+2.45%` `wloss_no_pqa`, **`+2.92 pp` `lua1200` `[+1.75, +4.17]`** (`93 vs 58`; primary `1,086`: `37 vs 17`), **`+1.17 pp` `ptr_stress` `[+0.50, +1.84]`** (`19 vs 5`), and **`+23.33%` `[+21.50, +25.47]` post-SFT Prose+Lua** (`4.1×` less catastrophic forgetting, with `eff_rank` rising `153.9 → 154.2` during SFT vs Scratch collapsing `140.5 → 114.1`!).
- **`G_v3_best` vs `G_v2_wide` (`1730`):** Beat `G_v2_wide` significantly on **identical-first-lookup pointer chasing (`19 vs 7`, `+1.00 pp [+0.25, +1.83]`; 2-hop `11 vs 1`, `sum` `14 vs 3`, holding `17 vs 11` post-SFT)** and **post-SFT Prose+Lua retention (`+0.76% [+0.32, +1.25]`)**, at zero extra parameters or FLOPs.

---

## 7. Phase 7: Zero-Training ("From Zero") Spectral Grafting Across the 8-Model Hula Zoo

Having mastered training-init grafting on `Loop30`, we inverted the question: **what if we remove all training-headroom handcuffs and compile 100% of a model's weights in closed form (0 gradient steps) across all 8 diverse Project Hula architectures?**

### 7.1 Six Pure-Step-0 Compiler Upgrades & Provenance
1. **Pure-CPU Phase 0 Ceiling Lab (`$0`):** Uncovered two critical compiler bugs — replacing strided token CV (which leaked adjacent passage tokens and crashed wide-MLP PPL `560 → 805`) with **passage-safe contiguous-block CV + streaming FP64 Gram accumulation**, and sharpening attention (`attn_strength = 2.0 → 10.0`, `induction = 14.0`) to prevent uniform attention soup (`596.7 → 563.5` PPL).
2. **25× Larger Zero-Leakage Anchor Bank (`1,300` passages, `190,425` fit + `31,747` held-out tokens):** Sampled strictly from training shards after programmatically blocking **`6,408` eval document hashes** and **`92,890` eval 16-grams** (`32` overlaps rejected), with **`future_peek_bytes = 0`**.
3. **Two Donor Bundles (`n_grid = 16, r_fit = 512`):**
   - **Bundle A (`crosslab`):** `SmolLM3-3B-Base` + `Gemma-4-E2B` + `Qwen3.5-4B`.
   - **Bundle B (`hula1b`):** Single exact-`8,192`-vocab `Mantis-Raptor` 1B EMA checkpoint (`50.1M` params).
4. **Dense `0M → 20M` Scratch Reference Curve (`Loop30` Scratch NorMuon):** Maps every Step-0 BPB to *"worth `N`M tokens of scratch training"* (`0M: 4.061` → `1M: 3.435` → `2M: 2.931` → `3M: 2.715` → `5M: 2.522` → `8M: 2.344` → `12M: 2.181` → `16M: 2.044` → `20M: 1.795`).

### 7.2 Master 8-Model Step-0 Leaderboard (Zero Gradient Steps — `52.4` H100 Minutes Total)

| Rank | Model (`Params`, `d`) | Best Config (Bundle & Layout) | Prose+Lua BPB | Prose / Lua | Reserved | AncPPL | **Scratch Eq** | P+L `t1 / t5` | `SpineCos` | `eff_rank` |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| — | *(Control)* `Scratch_0` | Random init *(8-model range)* | `4.025–4.063` | `3.37 / 5.04–5.10` | `4.42–4.47` | `8,243–9,132` | `0.00–0.06M` | `0.5–0.9% / 0.8%` | — | `117–775` |
| — | *(Control)* `E_full_A` | Emb-only *(8-model range)* | `3.736–4.040` | `3.12–3.34 / 4.69–5.11` | `4.07–4.39` | `4,314–8,130` | `0.03–0.52M` | `0.7–1.2% / 2.6%` | — | `70–277` |
| — | *(Control)* `G_shuf_A_r240` | Shuffled targets (`Loop30`) | `3.9901` | `3.358 / 4.961` | `4.3858` | `7,834.7` | `0.11M` | `0.7% / 1.9%` | `0.001` | `24.8` |
| — | *(Baseline)* `Emp_1gram` | Fit-only `190K` unigram | `3.1949` | `2.776 / 3.838` | `3.3171` | `1,183.8` | `1.50M` | `3.3% / 11.3%` | — | — |
| — | *(Baseline)* **`Emp_2gram`** | Fit-only `190K` bigram | **`2.7154`** | `2.468 / 3.095` | **`2.4005`** | **`309.2`** | **`3.01M`** | **`12.3% / 28.5%`** | — | — |
| **1** | **`ProbeLoop-50M`** (`49.5M`, `640`) | **`G_B_r512_shared`** *(B, shared)* | **`2.2004`** | `2.036 / 2.453` | **`1.9249`** | **`92.3`** | **`11.54M`** | **`16.2% / 35.6%`** *(Lua `21.8%`)* | `0.731` | `61.0` |
| — | `ProbeLoop-50M` | `G_A_r318` *(A, dual)* | `2.8839` | `2.601 / 3.319` | `2.9141` | `580.1` | `2.25M` | `11.9% / 26.2%` | `0.802` | `14.8` |
| **2** | **`Loop30`** (`29.4M`, `512`) | **`G_B_r480_shared`** *(B, shared)* | **`2.2685`** | `2.083 / 2.554` | `1.9763` | `106.9` | **`9.87M`** | `14.8% / 33.6%` *(Lua `19.3%`)* | `0.717` | `54.9` |
| — | `Loop30` *(Best Bundle A)* | **`G_A_r480_joint`** *(A, joint)* | **`2.8289`** | `2.588 / 3.200` | `2.8800` | `515.6` | **`2.50M`** | `11.4% / 25.4%` | `0.700` | `37.2` |
| — | `Loop30` *(1-pass vs 2-pass)* | `G_A_r240` / `2pass_r240` *(A, dual)* | `2.9161 / 2.9319` | `2.615 / 3.378` | `2.934 / 2.957` | `632.5 / 644.6` | `2.10M / 2.03M` | `11.4% / 11.6%` | `0.800` | `12.8` |
| **3** | **`Chameleon-38M`** (`38.3M`, `512`) | **`G_B_L6_r480_shared`** *(B, shared)* | **`2.2980`** | `2.085 / 2.625` | `2.0276` | `112.0` | **`9.15M`** | `15.3% / 33.6%` *(Prose `11.0%`)* | `0.703` | `51.7` |
| — | `Chameleon-38M` | `G_A_L6_normal` *(A, dual `r=240`)* | `3.0794` | `2.641 / 3.752` | `3.2119` | `958.5` | `1.73M` | `10.0% / 23.2%` | `0.786` | `12.9` |
| **4** | **`Gemma-48M`** (`48.0M`, `1536`) | **`G_B_r512_P1`** *(B, dual, 1-pass)* | **`2.5461`** | `2.281 / 2.954` | `2.1432` | `183.6` | **`4.76M`** | `10.8% / 27.0%` | `0.602` | `70.2` |
| — | `Gemma-48M` *(Spectral vs Copy)* | `G_A_r512_P1` vs **`RawCopy_F_cal`** | **`3.0975`** vs `4.0181` | `2.727 / 3.667` | `3.062` vs `4.405` | `870.7` vs `8,247` | `1.70M` vs `0.07M` | `7.9%` vs `0.0%` | `0.675` | `17.7` |
| **5** | **`Kestrel-25M`** (`25.2M`, `512`) | **`G_B_R4`** / `G_A_R4` *(dual `r=240`)* | **`2.5753`** / `3.0047` | `2.286 / 3.019` | `2.302` / `3.001` | `225.3` / `720.1` | **`4.46M`** / `1.88M` | `12.7% / 28.3%` | `0.675` | `29.5` |
| **6** | **`Shrew-16M`** (`16.6M`, `384`) | **`G_B_R2`** / `G_A_R2` *(dual `r=190`)* | **`2.6907`** / `3.0030` | `2.383 / 3.164` | `2.412` / `2.999` | `291.6` / `752.4` | **`3.26M`** / `1.89M` | `11.8% / 25.7%` | `0.692` | `27.3` |
| **7** | **`Mantis-Raptor`** (`50.1M`, `512`) | **`G_B_C3`** / `G_A_C3` *(dual `r=240`)* | `2.8291` / `3.0699` | `2.505 / 3.328` | `2.632` / `3.172` | `411.8` / `925.4` | `2.50M` / `1.75M` | `13.8% / 29.7%` | `0.699` | `40.4` |
| **8** | **`Firefly-27M`** (`27.1M`, `512`) | **`G_B_C3`** / `G_A_C3` *(dual `r=240`)* | `2.9592` / `3.1222` | `2.588 / 3.530` | `2.775` / `3.221` | `557.6` / `1,007` | `1.98M` / `1.65M` | `11.6% / 26.6%` | `0.660` | `34.6` |

### 7.3 Four Major Architectural Discoveries at Step 0

1. **Cross-Tokenizer Friction Confirmed as the #1 External-Donor Bottleneck:** Bundle B beat Bundle A by **`-0.560` BPB** on `Loop30` (`2.269 vs 2.829`, CI `[-0.728, -0.408]`) and **`-0.684` BPB** on `ProbeLoop-50M` (`2.200 vs 2.884`, CI `[-0.876, -0.507]`). Causal byte-boundary lag (`~24%` lagged positions across mismatched BPE vocabularies) is the primary barrier keeping external 3B–4B ensembles slightly behind `Emp_2gram` (`2.715`), whereas exact-vocab compilation blew right past `Emp_2gram` across 6 of 8 architectures.
2. **Width Scales Cleanly (`384 → 512 → 640`), But Depth Beats a Single Ultra-Wide Block (`Gemma-48M`), and Spectral Grafts Obliterate Raw Copy `F`:**
   - `ProbeLoop-50M` (`d=640`, cross-attention core attending to frozen `C = mem_norm(E)`) led the entire zoo (`-0.068` BPB over `Loop30`, CI `[-0.090, -0.049]`).
   - On `Gemma-48M` (`d=1,536, d_ff=6,144`), copying `45.7M` native weights directly from `Gemma-4-E2B` Layer 0 + `7,715` byte-matched embeddings (`RawCopy_F`) was dead at Step 0 (`4.018` BPB calibrated, `0.0%` Top-1, outputting `'Georg Georg...'`), because Layer 0 outputs Layer-1 coordinates, not final-readout coordinates. Spectral compilation crushed `RawCopy_F` by **`-0.921` BPB (Bundle A)** and **`-1.472` BPB (Bundle B)**, while forcing 4 unmodulated weight-tied passes (`P=4`) degraded `Gemma-48M` from `3.098` to `3.532` BPB.
3. **`Chameleon-38M` Continuous-Depth Chebyshev Weight-Manifold Causal Proof (Exact Same Weights, `G_A_r240`):**
   - `L=6 normal`: **`3.0794` BPB** (`t1 = 10.0%`, `SpineCos = 0.786`).
   - Beat its own `L=0` (`3.6689`, `-0.590` BPB, CI `[-0.764, -0.429]`).
   - Beat a **separately compiled optimal `L=0` front-end+coda (`3.1317`, `-0.052` BPB, CI `[-0.084, -0.030]`)**.
   - Beat exact reversed depth order **`L=6 reverse_tau` (`3.4017`, `+0.322` BPB worse, `t1` plunged `10.0% → 3.0%`)**.
   - Crushed single tied matrix **`L=6 basis0_only` (`5.1462`, `AncPPL = 159,714`, `SpineCos = 0.058`)**.
   - *Honest caveat:* Off-grid OOD extrapolation (`L = 3, 9, 12, 18`) diverged (`3.88–4.38` BPB) due to unregularized polynomial curvature off the 6 collocation nodes.
4. **Recurrent Depth Curves & The `exit_boundary` / `shared_tied` Discovery:**
   - Every looped core strictly improved from `0` cycles to its compiled target depth — `Kestrel-25M` (`R = 0→2→4`: `3.252 → 3.030 → 3.005`, `-0.247` BPB, **with compiled 32 FiLM specialists edging `R4_no_film` `3.0047 vs 3.0135`**, Lua `3.564 vs 3.600`), `Mantis-Raptor` (`C = 0→1→3`: `3.354 → 3.172 → 3.070`, `-0.284`), `Firefly-27M` (`C = 0→1→3`: `3.426 → 3.231 → 3.122`, `-0.303`), and `Shrew-16M` (`R=2` `3.003` edging `zero_core` `3.009`) — then diverged when unrolled `2×–3×` past target depth.
   - At matched `dual_tied r=240`, `Kestrel-25M` (`2.575`) outperformed `Mantis-Raptor` (`2.829`) and `Chameleon` (`2.844`) because `Kestrel` lacks an `exit_boundary` norm reset before `Coda`. Switching `Chameleon` to `shared_tied r=480` completely bypassed that penalty (**`-0.546` BPB**: `2.844 → 2.298`)!

### 7.4 Step-0 Raw Greedy Generation Gallery & Honest Capability Boundary
Crossing `~2.30` BPB under `shared_tied` triggered a dramatic qualitative phase transition from repetition loops into coherent English clauses and valid Lua syntax — with **0 gradient steps**:
- **`Gemma-48M` Raw Copy `F` (`4.018` BPB):** Lua → `' consid Georg Georg Georg...'` · Prose → `' Natural Natural deal deal...'`
- **`Loop30` `G_A_r480_joint` (`2.829` BPB):** Technical → `' is a single number of a single or...'` · Lua trace → `'--  10\n--  1000\n--  1000'`
- **`Chameleon-38M` `G_B_L6_r480_shared` (`2.298` BPB):** Lua → `'local function get_value_value + 1 + 1...'` · Trace → `'\tlocal c = {x + 1 + 10000...'`
- **`Loop30` `G_B_r480_shared` (`2.269` BPB):** Lua → **`'end\nfunction get(x)\n    if (x + 1 + 1...'`** · Trace → **`'local function get_value(x)\n    if (type == "x+x...'`**
- **`ProbeLoop-50M` `G_B_r512_shared` (`2.200` BPB):**
  - Prose: **`' is a very good, and it is not a good, but it is not just as the most important for the. The first of the 100'`**
  - Lua: **`'end\nfunction get(t) return true end\n  end\n    return {\n    -- 10000...'`**
  - Trace: **`'local function get(x, x, y) return x + x + y + y...'`**

**Honest Step-0 Limits:** Random-token synthetic `[A B ... A -> B]` induction Top-1 remained **`0.0%`** across all Step-0 models (and across `0M → 20M` Scratch training too), though `ind_beat_foil` rose cleanly above 50% chance to **`61.9%`** (`+0.803` nats logit margin, `75.0%` at lag 4 on `ProbeLoop-50M` vs `0.000` nats for `Scratch_0`). Zero-shot contrastive `PrOntoQA` (`~50.0%`) and contrastive `Lua` (`~49.5–50.7%`) stayed at chance — establishing a crisp boundary between strong Step-0 statistical/syntactic language modeling (`11.5M`-token equivalent) and emergent symbolic reasoning.

---

## 8. Synthesized Playbook, Honest Caveats & Next Frontier

### Ten Concrete Engineering Principles Learned
1. **Graft at Step 0, never post-hoc.** Converged checkpoints reject external geometric rotations (`0/12` improved); Step-0 compilation lets optimizer co-adaptation build around the donor spine (`SpineCos = +0.44` permanent retention).
2. **Optimize differently for training-init vs pure Step-0.** Training initializations need **dual-organ headroom** (`dual_tied`, `rank = 96`, `62%` free complement, balanced `8.5×/7.5×` KO) so gradient descent never hits a capacity ceiling; pure zero-training models want **full-width `shared_tied`** (`r = 480–512`) and `100%`-`d_ff` compilation.
3. **Never starve the free complement at readout or inside RMSNorm.** Equalized `final_norm (1.0/1.0)`, low ballast `b0 = 5.0`, and live free residual init (`0.005`) turned v1's `+0.35%` tie into v2's `+4.02%` win.
4. **Always run Dual-Organ Knockout + matched shuffled/spectrum controls.** Knockout diagnosed v1's hidden 220× bottleneck; spectrum & intermediate-shuffle controls separated semantic transfer from singular-value conditioning and isolated the `H_0 → H_L` functional body as the true SFT anti-forgetting anchor.
5. **Pair tied Stage-0 with `RailSafeNorMuonAdamW` during pretraining — then use plain AdamW drop-in for SFT.** Rail-isolated Newton-Schulz rescued Stage-0 pretraining by `+14.49%`; once converged at `b0 = 5.0`, plain unfrozen AdamW worked out of the box during SFT with `<0.001` rail drift and `3×–4×` less forgetting.
6. **Compile multi-horizon attention + asymmetric induction heads (`G_v3_best`).** At zero extra parameters or FLOPs, `G_v3` doubled-to-tripled identical-first-lookup pointer chasing (`19 vs 7` vs `G_v2`; `2-hop: 11 vs 1`) and improved post-SFT retention (`+0.76%`).
7. **Always use passage-safe contiguous-block CV and `future_peek_bytes = 0` when fitting wide MLPs.** Strided token CV leaks neighbor tokens and causes catastrophic ridge under-regularization on `1,536–6,144`-wide SwiGLU blocks.
8. **Lead with Prose+Lua BPB, `wloss_no_pqa`, and executable/counterfactual tasks — never trust uncalibrated synthetic text BPB.** Our PrOntoQA audit saved the entire program from optimizing premise-memorization noise.
9. **Beware finite-generator structural saturation (`lua_key`).** Exact-string deduplication (`0/1200`) still allows variable-renamed isomorphism overlap in tiny combinatoric families; report both full panels and strictly `lua_key`-novel subsets.
10. **Attack cross-tokenizer alignment next.** Exact-vocab teachers beat `100×` larger cross-lab teachers by `0.56–0.68` BPB at Step 0; closing byte-boundary tokenizer lag is the single largest untapped lever for external-donor grafting.

### Honest Limitations & Open Failure Modes
- **PrOntoQA balanced reasoning** stayed at `~50%` across all `100M–300M` pretraining, zero-CoT SFT, and Step-0 runs (requiring progressive trace-dropping iCoT rather than pretraining initialization alone).
- **Stage-2 2-pass recurrence at short 50M horizons** still trailed FLOP-matched 1-pass on raw BPB despite `G`'s `2.75×` stronger Pass-2 utilization.
- **Step-0 OOD depth extrapolation** diverged on every looped and Chebyshev model once unrolled past its compiled target depth (`L ≠ 6`, `R > 4`, `C > 3`).
- **`Firefly-27M` Kuramoto phase oscillators** were zero-initialized for closed-form SwiGLU fitting (non-zero phase-coupled dynamics remain uncompiled at Step 0).
- **No `1B`-token finished shorter-schedule `Loop30` `G_v3` run yet:** All `Loop30` runs tested matched `100M–300M` budgets (plus `374M` Stage-2 continuations); measuring wall-clock savings on a finished shorter `240M` vs `300M` or `1B` schedule remains an important final production check.

### Highest-Leverage Next Experiments
1. **Multi-Hula-1B Exact-Vocab Step-0 Ensemble (`shared_tied` across all 8 models):** Ensembling 3–4 diverse trained 1B Hula checkpoints (`Mantis-Raptor` + `Loop30` + `Kestrel` + `Chameleon`) under `shared_tied` could break pure zero-training models **below `2.0` BPB (`16M+` scratch-token equivalence)**!
2. **Phase 3 (`50M`-Token Zoo Training Sanity Check):** Promote `ProbeLoop-50M`, `Chameleon-38M`, and `Loop30` (`Scratch` vs `Max-Step0 shared_tied` vs `Headroom-Step0 dual_tied`) to verify how Step-0 compilation translates into trained speedups across architectures beyond `Loop30`.
3. **Finished Shorter-Schedule & `1B`-Token `G_v3_best` Production Run:** Confirm direct dollar/GPU-hour savings (`250M` `G_v3_best` vs `300M` Scratch, and `1B` horizon + iCoT SFT).
4. **Byte-Boundary / Tokenizer-Bridge Alignment for External 3B–9B Donors:** Eliminate the `-0.56` to `-0.68` BPB cross-tokenizer gap identified in Phase 7 so external multi-billion-parameter donors unlock the same sub-`2.2` BPB Step-0 regime.

---

## Complete Artifact & Source Index

- **Hub & Core Code:** [spectral-grafting/README.md](../../spectral-grafting/README.md) · [`stage0_loop30.py`](../../shared/spectral_graft/stage0_loop30.py) · [`rail_safe_muon.py`](../../shared/spectral_graft/rail_safe_muon.py) · [`zero_shot/`](../../shared/spectral_graft/zero_shot/) · [`recipient_eval.py`](../../shared/spectral_graft/recipient_eval.py) · [`diagnostics.py`](../../shared/spectral_graft/diagnostics.py) · [`lua_panels.py`](../../shared/spectral_graft/lua_panels.py)
- **Phase 1–2 Reports & Audits:** [external_graft_screen.md](external_graft_screen.md) ([audit](../audits/external_graft_screen_v1.json)) · [spectral_graft_results.md](spectral_graft_results.md) ([e1](../audits/raptor_cycle_compression_v1.json) · [e2](../audits/kestrel25_spectral_v1.json)) · [kestrel25_graft_bc.md](kestrel25_graft_bc.md) ([audit](../audits/kestrel25_h100_bc_v1.json)) · [kestrel25_qwen_width.md](kestrel25_qwen_width.md) · [kestrel25_gemma_base_width.md](kestrel25_gemma_base_width.md) · [kestrel25_gemma_ffn.md](kestrel25_gemma_ffn.md) · [kestrel50_qwen_300m.md](kestrel50_qwen_300m.md) · [kestrel25_prontoqa.md](kestrel25_prontoqa.md) ([audit](../audits/kestrel25_prontoqa_v1.json))
- **Phase 3–6 (`Loop30` Stage-0 v1 → v3) Reports & Audits:** [v1 100M](loop30_stage0_screen.md) ([audit](../audits/loop30_stage0_screen_v1.json)) · [v2 100M](loop30_stage0_v2_screen.md) ([audit](../audits/loop30_stage0_screen_v2.json)) · [v2 300M](loop30_stage0_300m_v2.md) ([audit](../audits/loop30_stage0_300m_v2.json)) · [300M Follow-Up, SFT & Stage-2](loop30_stage0_300m_followup.md) ([audit](../audits/loop30_stage0_300m_followup_v1.json)) · [v3 Campaign (Phase 1 & 2, Seed 1730)](loop30_stage0_v3_campaign.md) ([p1 audit](../audits/loop30_stage0_v3_phase1_v1.json) · [p2 audit](../audits/loop30_stage0_v3_phase2_300m_s1730_v1.json))
- **Phase 7 (Zero-Training 8-Model Zoo) Report & Audit:** [zero_training_spectral_graft_zoo.md](zero_training_spectral_graft_zoo.md) ([audit](../audits/zero_training_spectral_graft_zoo_v1.json) · [plan](../../plans/zero_training_spectral_graft_zoo.md))
