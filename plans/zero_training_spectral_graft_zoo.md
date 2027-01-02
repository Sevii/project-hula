# Zero-Training ("From Zero") Spectral Grafting Across the Hula Model Zoo

**Proposed experiment plan · 1 January 2027 · Pure CPU Phase 0 (`$0`) + ~40 min 1× H100 Phases 1–2 (`~$2.50`) · No runs launched**

## Motivation & Core Question

All prior Project Hula spectral-graft campaigns (`v1` → `v2` → `v3`) optimized grafts to be **good training initializations** for 100M–300M tokens on a single architecture (`Loop30` Stage 1). To leave room for gradient descent, those recipes deliberately threw away most of the model's immediate Step-0 capacity:

- Only **37.5%** of `Loop30`'s residual width (`rank = 96` × 2 = `192/512`) was compiled; the remaining `318` dimensions were left random.
- Only **25–33%** of each MLP (`n_proto = 384–512` out of `1,536` channels) was compiled; the remaining ~70% was left random.
- Fits used only **118 anchor passages (`9,601` fit tokens)**, starving high-dimensional ridge solvers of data.

Even under those handcuffs, `Loop30` dropped at **Step 0 (zero gradient steps)** from Scratch `4.057` Prose+Lua BPB (`anc_ppl = 8,907`) to **`3.270` BPB (`anc_ppl = 635`)**, and `3.125` BPB (`anc_ppl = 600.9`) at `rank = 128`.

This plan asks two completely new questions:

1. **Pure Step-0 Ceiling:** When we remove the training-headroom handcuffs and compile **100% of a model's weights** from frozen donors in closed form (zero optimizer steps), **how good can a 16M–50M compiled transformer get immediately after compilation** — measured in unseen BPB, scratch-token equivalence (*"as good as `N` million tokens of scratch training"*), next-token accuracy, in-context copy/induction, zero-shot contrastive reasoning/Lua probes, and raw text generation?
2. **Architectural Zoo Compatibility:** Project Hula has **radically diverse architectures** (flat/2-pass dense, narrow micro-MoE, wide cross-attention loops, continuous-depth Chebyshev weight manifolds, two-gear routed MoE, FiLM specialist loops, Kuramoto phase oscillators, and ultra-wide Gemma-4 native blocks). **Which architectures natively absorb zero-training spectral grafts best, and can recurrent/continuous-depth cores strictly improve Step-0 performance as we dial up depth `R` or `L` with zero training?**

---

## Six Compiler Levers for Maximum Step-0 Performance

Every prior lever stays intact (multi-donor Generalized Procrustes Alignment, dual-organ tied embeddings, residual-stream RMS equalization, exact parameter-count preservation). To push pure Step-0 quality as far as mathematically possible, we add and ablate **six pure-Step-0 upgrades** cumulatively on `Loop30` before fanning out to the zoo:

| Lever | Prior Training-Init Recipe (`v3`) | Pure Step-0 Upgrade | Why It Should Slash Step-0 BPB |
|---|---|---|---|
| **1. Full-Width Spine** | `rank = 96` (`dual_tied`, 37.5% of `d = 512`) | Sweep `rank` up to **95–99% of `d_model`** (`240–254` on `d = 512`, `318` on `d = 640`, `190` on `d = 384`, `512–766` on `d = 1,536`), zero free noise | Eliminates the 62% random subspace that added dead noise at Step 0; unlocks clean width scaling across `d = 384 → 1,536`. |
| **2. 100%-`d_ff` Structured SwiGLU & MoE Compilation** | `384–512` random-subsample prototypes (~30% of `d_ff`) | **Linear-transport paired SwiGLU channels** (exact skip-transition `H_l → H_{l+1}` encoded via `SiLU(+v)·(+v) + SiLU(-v)·(-v)`) + **spherical k-means prototypes filling 100% of `d_ff`** + exact ridge `W_down`; for MoE cores, **k-means cluster transitions into `E` experts** with centroid `router.weight` | Uses every MLP and MoE parameter productively instead of leaving 70% random; gives MoE routers meaningful zero-shot specialization. |
| **3. Data-Driven Attention + NoPE Induction** | Hand-set `delta = 1,2,4,8,16` + 1 induction head | Keep multi-horizon + asymmetric induction heads, add **CCA/bilinear data-driven `W_q, W_k`** from donor attention deltas and **full-rank ridge `W_v, W_o`**. In 50% Partial-RoPE models (`rotary_dim = 32`), place positional offsets in the RoPE half and content-copy/induction keys in the **NoPE half** | NoPE keys do not decay or rotate with distance, making closed-form induction heads fire accurately across arbitrary prompt lags at Step 0. |
| **4. 25× Larger Zero-Leakage Anchor Bank + Strict Prefix Alignment** | `118` passages (`9,601` fit tokens), nearest-char alignment (~10% future-byte peek) | **`1,500` training-shard passages (`~250K` fit + `~30K` held-out anchor tokens)** verified strictly disjoint from every eval set + **exact prefix-only byte alignment** (zero future bytes) | Solves the `N ≈ 6 × d_ff` sample-starvation bottleneck so high-rank spines (`rank = 240+`) and full `1,536–6,144` MLPs generalize instead of overfitting anchors. |
| **5. Stronger & Exact-Vocab Donors** | 3B–4B cross-lab ensemble (`r_fit = 384`, `n_grid = 8`) | Compare (A) cached 3B–4B bundle (`$0`), (B) upgraded **cross-lab ensemble (`n_grid = 16`, `r_fit = 512–768`)** with larger open donors (`Qwen3.5-9B` / `Gemma-4-E4B` / `SmolLM3-3B`), and (C) **exact-8K-vocab Hula-native 1B teacher** (`Mantis-Raptor` / `Loop30` from `runs/`) | Cleanly separates **cross-tokenizer alignment loss** (Bundle B vs C) from **architectural compression loss** across the zoo. |
| **6. Exact Forward-Replay Coordinate Refinement** | Single open-loop ridge pass per block | **2-pass closed-loop forward replay:** compile layer `l` using the *actual* student activations propagated through layers `0..l-1` (including exact `ConvexAnchorGate`, 4-lane `mHC`, `exit_boundary`, and `final_norm`), then fit exact tied-readout gains + unigram/residual calibration strictly on fit tokens | Prevents compounding residual-norm or lane-mixing drift across 8–18 layers, especially critical for looped cores and `exit_boundary`. |

---

## Target Model Zoo (8 Representative Architectures Across 5 Topologies)

All 8 targets use the exact pinned `8,192`-vocab Hula tokenizer (`de370561...`), preserve `count_parameters() == EXACT_PARAMS` with **zero architectural modifications**, and cover every major structural family in Project Hula.

| # | Model | Exact Params | Width `d` / `d_ff` | Attention / Norms / Structure | Specific Step-0 Compilation Strategy & Research Question |
|---|---|---:|---|---|---|
| **1** | **[Loop30](../models/loop30/config.py)** *(1-pass & 2-pass)* | `29,368,832` / `29,377,040` | `512` / `1,536` | Full RoPE, `8Q/4KV`, gained `RMSNorm`, 8 untied blocks (`2 in + 4 core × {1,2} + 2 out`) | **Primary ceiling lab.** Tests all 6 compiler levers at `P = 1`, then tests **2-pass Stage-0 compilation** (fitting a 12-depth donor trajectory into `2 + 4×2 + 2` via `core_gates` and unshared P2 norms). |
| **2** | **[Shrew-16M](../models/shrew16/config.py)** | `16,617,216` | `384` / `768` (+16×256 MoE) | Full RoPE, `6Q/2KV`, `1 Prelude + 2 shared Micro-MoE Core × R + 1 Coda` (`R >= 1`) | **Narrow-width floor (`d = 384`) + MoE compiler test.** Compiles `1` shared + `16` k-means-clustered routed experts (`d_expert = 256`, top-2) with centroid `router` weights. Sweeps `R = 1, 2, 4, 6`. |
| **3** | **[ProbeLoop-50M](../models/probeloop50/config.py)** | `49,491,200` / `50,054,400` | `640` / `2,240` | Full RoPE, `10Q/5KV`, `2 in + 4 cross-attn core (frozen C = mem_norm(E)) + 2 out` | **Wider dense stream (`d = 640`, `rank <= 318`).** Tests cross-attention core compilation (`K, V` from frozen `C`; `Q, O` from evolving `z`) and `1.25×` width scaling over `Loop30`. |
| **4** | **[Chameleon-38M](../models/chameleon38/config.py)** *(Showcase)* | `38,272,154` | `512` / `1,024`–`1,728` | 50% Partial RoPE, QK-norm, `Prelude + 4 UNTIED Sync + Latch + K=6 Chebyshev Burrow (1,728) + Compare + exit_boundary + Coda` | **Continuous-depth weight-manifold showcase.** Solves closed-form Chebyshev least squares $W_{\text{basis}} = \arg\min \sum_l \|\sum_{k=0}^5 c_k(\tau_l) W^{(k)} - W^*(\tau_l)\|_F^2$ to pack a full `L`-layer depth-varying donor trajectory into 6 basis blocks! Sweeps **`L = 0, 3, 6, 9, 12, 18`** + exact built-in controls (`normal` vs `basis0_only` vs `reverse_tau`) on identical weights! |
| **5** | **[Mantis-Raptor](../models/mantis_raptor/config.py)** *(50M)* | `50,068,592` | `512` / `1,536` (+64A + 64B MoE) | 50% Partial RoPE, `Prelude + 4 UNTIED Sync + Latch + 64-exp Gear A Burrow + 64-exp Routed Gear B Compare + Coda (1,792)` | **Two-gear 128-expert MoE test.** Compiles untied 5-layer front-end + Coda (`R = 0`), then compiles clustered Gear A Latch-MoE + Gear B Compare-MoE and tests whether `R = 0 → 3 → 6 → 9` strictly lowers Step-0 BPB (plus direct comparison to trained 1B Raptor!). |
| **6** | **[Kestrel-25M](../models/kestrel25/config.py)** | `25,210,552` | `512` / `1,024` (+32 FiLM) | 50% Partial RoPE, `Prelude + 1 TIED Sync × 4 + Latch + 32-specialist FiLM Burrow (512) + Coda (1,280)` | **Tied-Sync cost + FiLM specialist compilation.** Directly contrasts tied `Sync × 4` vs untied `4 × Sync` (`Chameleon`/`Raptor`) at `R = 0`, then compiles 32 top-4 token-cluster FiLM modulators inside the 512-wide dense Burrow (`R = 0, 2, 4, 8, 12`, with `disable_conditioning` ablation). |
| **7** | **[Firefly-27M](../models/firefly27/config.py)** *(Exotic Core)* | `27,144,888` | `512` / `1,024` (+Kuramoto + 32 MoE) | 50% Partial RoPE + Content-NoPE phase rotation, `Prelude + 1 TIED Sync × 4 + Latch + Kuramoto Gear B (1,024) + 32-exp Gear A + Coda` | **Exotic non-transformer dynamical core.** Compiles the shared Trapdoor backbone (`R = 0`), then compiles Phase-Gated SwiGLU (`1,024`), `W_theta0`, and Content-NoPE phase projections (`W_k_phase, W_q_phase`) so oscillator phases modulate cross-attention content keys (`R = 0, 3, 6, 9`, with `zero_nope_phase` / `uncoupled` / `scramble_theta` ablations). |
| **8** | **[Gemma-48M](../models/gemma48/config.py)** | `47,980,548` | `1,536` / `6,144` | Gemma-4 half-split RoPE, `8Q/1KV`, `head_dim = 256`, 512-tok sliding window, 4-pass shared block, `30·tanh` logit cap | **Ultra-wide (`3×` Loop30 width) & native-copy head-to-head.** Directly compares (a) **Raw Gemma-4-E2B Layer-0 weight copy (`F`)** vs (b) **Full-width spectral graft (`G-full`, `rank = 512–766`, `d_ff = 6,144`, calibrated `final_norm` + `readout_log_scale`)** across `passes = 1, 2, 4`. Completes the **`d = 384 → 512 → 640 → 1,536` Step-0 width scaling law!** |

> **Shared Front-End Bonus (`Zero Extra Cost`):** Because `Trapdoor-24M`, `Mantis-Turbo`, `Cuttlefish-31M` (`sync_blocks = 2`), `Nautilus-24M`, and `Weaver-29M` all share the exact same `Trapdoor24` `Prelude + Sync + SyncAnchor + MemoryLatch + Coda` trunk, the modular Trapdoor Front-End compiler written for Models 4–7 can score any additional Trapdoor-family model at `R = 0` (and with plug-in core compilers) in minutes if desired.

### Subtle Architectural Pitfalls Handled Explicitly by the Compiler

Verified directly in `models/*/model.py`:

1. **`exit_boundary` scale reset (`models/mantis_turbo/model.py:55-68`):** `Chameleon-38M`, `Mantis-Raptor`, `Firefly-27M`, `Cuttlefish-31M`, `Nautilus-24M`, and `Weaver-29M` apply `parameter_free_rms(pool) + 0.1 * parameter_free_rms(h_sync)` right before `Coda`. The compiler will NOT assume `Loop30`'s `rms = 4.0` scale; instead, it propagates exact post-`exit_boundary` activations when solving `Coda` SwiGLU and calibrating `final_norm`.
2. **50% Partial RoPE + Per-Head QK-RMSNorm (`models/trapdoor24/model.py:92-141`):** `rotary_dim = 32` out of `head_dim = 64`, with `q_norm` and `k_norm` applied *before* RoPE. Positional lookback heads go strictly into dims `0:32`; content-matching / induction heads go strictly into the NoPE slice `32:64`, and `q_norm.weight / k_norm.weight` are scaled cleanly to set head sharpness.
3. **`ConvexAnchorGate` (`sync_anchor`) and 4-lane `mHC` Sinkhorn mixing:** Closed-loop forward replay (Lever 6) runs the exact `sync_anchor` (`gamma ≈ 0.10`) and `SubLayerLaneMHC` operators between layers when computing regression inputs, guaranteeing zero train/inference mismatch while preserving default controller weights (and optionally compiling `w_ro`/`b_ro` readout weights for clean 4-lane collapse).
4. **`Gemma-48M` `sqrt(1536)` input scaling, `c = 0.01855` scalar, and `30·tanh` soft-cap (`models/gemma48/model.py:1-15`):** Raw Layer-0 copy uses Gemma's `c = 0.0185546875`; spectrally compiled `Gemma-48M` uses `c = 1.0`, fit-calibrated `final_norm` + `readout_log_scale`, and `gate_logits` initialized to match the compiled pass trajectory (`passes = 1..4`).
5. **`Shrew-16M` requires `n_passes >= 1` (`models/shrew16/model.py:676`):** Depth sweeps start at `R = 1` (with zeroed-core weights as the 0-core baseline).

---

## Immediate Post-Graft Evaluation Suite (Zero Gradient Steps)

Every compiled model and control is evaluated with **0 optimizer steps** under strict zero-leakage provenance across four capability tiers:

| Tier | Metric | Dataset / Exact Protocol | What It Tells Us |
|---|---|---|---|
| **Tier 1: Language Modeling & Scratch Equivalence** | **`prose_code_bpb`** *(Primary)*, Prose BPB, Lua BPB, **Reserved BPB**, Held-out Anchor BPB/PPL, **`N_eq` Scratch-Token Equivalence** | Frozen `BPB_SHA256` 135-doc cohort (`55,419` Prose+Lua bytes) + 137-doc Reserved cohort + held-out anchor split (all 100% disjoint from fit anchors). Mapped onto a dense `0M → 20M` `Loop30` scratch curve logged every 1M tokens. | Exact unseen language modeling quality + intuitive translation: *"This zero-training compiled model matches a scratch model trained for `N`M tokens."* |
| **Tier 2: Token Accuracy & In-Context Circuit Probes** | **Top-1 / Top-5 / Top-20 next-token accuracy** (Prose & Lua separately), **Synthetic In-Context Copy/Induction Accuracy** (`[A B ... A → B]` at lags `4, 16, 64, 128`), **Lua Keyword & Identifier Recall Accuracy** | Disjoint Prose+Lua docs + deterministic 200-prompt synthetic induction battery (random token bigrams/trigrams repeated after distractor spans). | Proves whether the model actually performs **contextual multi-token computation & induction** at Step 0 vs static unigram/bigram guessing. |
| **Tier 3: Zero-Shot Downstream Micro-Tasks & Generation** | **Paired PrOntoQA Log-Prob Accuracy** (`588` balanced true/false pairs: accuracy, pair solves, entropy), **Contrastive Lua Answer Log-Prob** (`600` pairs: `P(true_ans) > P(twin_ans)`), **Greedy `lua600`** (12-tok decode), **Fixed 5-Prompt Generation Gallery** (Prose + Lua + Copy, greedy & `T = 0.7`) | Pinned `prontoqa` (`ROSTER_SHA256`) and `lua600` (`LUA_SHA256`) rosters. Contrastive log-prob gives continuous signal even before greedy fluency emerges; generation gallery lets us visually inspect raw Step-0 outputs. | Shows what a zero-training model can *actually answer and generate* right out of the compiler. |
| **Tier 4: Depth-Scaling & Architectural Diagnostics** | **Step-0 Depth Curve** (`R = 0, 1, 2, 3, 6, 9, 12` or `L = 0, 3, 6, 9, 12, 18` or `P = 1, 2, 4`), **Built-in Mechanism Ablations** (`Chameleon` `basis0_only`/`reverse_tau`; `Kestrel` `disable_conditioning`; `Firefly` `zero_nope_phase`/`uncoupled`; `Raptor` `disable_routed`), **`val_cos(l)`**, **`SpineCos`**, **`eff_rank`**, compile time (s), exact param count | Evaluated on the exact same compiled weights with zero re-compilation. | **Causal proof** that the architecture's recurrent/continuous-depth/exotic core itself improves Step-0 quality (not just the front-end!). |

### Mandatory Matched Controls (Per Model)

1. **`Scratch-0` (Random Init):** Standard Hula initialization (~`4.06` BPB, ~`0.01%` top-1 accuracy).
2. **`Emp-1gram` / `Emp-2gram` (Data Ceiling Baseline):** Empirical smoothed unigram & bigram models estimated on the *exact same fit anchor tokens* (scored in BPB & top-1/top-5 accuracy on the exact same Prose+Lua cohort). Any compiled transformer must decisively beat `Emp-2gram` to prove non-trivial contextual computation!
3. **`E-full` (Embedding-Only Graft):** Full-width dual-organ compiled `tok_emb` + calibrated `final_norm` + random body (`~3.71` BPB on `Loop30`). Isolates the exact gain contributed by compiling the transformer/recurrent body!
4. **`G-shuf` (Target-Shuffled Graft):** Identical compiled embeddings, identical weight norms, scrambled internal donor trajectories. Proves gains come from true representational alignment rather than norm conditioning.

---

## Phased Execution Plan & Compute Budget

The campaign is structured into **three clean stop/go phases** so we get immediate, `$0` feedback before touching paid GPU compute.

### Phase 0 — Pure-CPU Step-0 Ceiling Lab on `Loop30` (`$0`, local cached bundles, ~1–2h dev + ~10 min CPU)

- **Inputs:** Already-cached local 3-donor cross-lab bundle (`tmp/hf_donor_bundles/hula_anchors_v1_g8_r384_t192/*.npz`) + local exact-vocab Hula-1B donor captured from `runs/` via `capture_local_hula_donor`.
- **Experiments (all on `Loop30`, Step 0 only):**
  1. Benchmark `Scratch-0`, `Emp-1gram`, `Emp-2gram`, `E512_dual_emb`, and existing `G_v3_attn_induct` (`3.270` BPB) on the new 4-tier Step-0 eval suite.
  2. Ablate Levers 1, 2, 3, and 6 cumulatively (`rank = 96 → 160 → 200 → 240`, `n_proto = 512 → full 1,536` with linear-transport + k-means channels, data-driven attention, 2-pass closed-loop replay).
  3. Compare **3-donor cross-lab bundle** vs **exact-vocab Hula-1B donor** at Step 0 to quantify cross-tokenizer friction immediately!
  4. Test **Loop30 2-pass Stage-0 compilation** (`P = 1` vs `P = 2`).
- **Stop/Go Gate → Phase 1:** Confirm whether Lever 1+2+6 visibly breaks below `3.0` BPB (or hits clear sample starvation on the 9.6K-token fit set, confirming that scaling to 250K fit tokens in Phase 1 is the primary lever).

### Phase 1 — High-Coverage Zero-Leakage Donor Capture & Scratch Equivalence Curve (`~20 min` on 1× H100, `~$1.20`)

- **Zero-Leakage Anchor Builder (`1,500` fit + `150` held-out passages ≈ `250K` fit tokens):**
  - Sample balanced Prose + Lua + synthetic-reasoning passages *strictly from training shards* (never val/reserved).
  - Programmatically verify **zero SHA-256 / 16-gram / normalized-Lua-program overlap** against `BPB_SHA256`, Reserved, `lua600`, `lua1200`, `ptr_stress`, and `prontoqa_588`.
  - Implement **exact prefix-only byte alignment** (fixing the 10% donor future-peek documented in [next-experiments.md](../spectral-grafting/next-experiments.md#L64-L69)).
- **Donor Capture (cached permanently on Modal volume `hula-stage0-donor-bundles`):**
  - **Bundle A (`crosslab_v2_g16_r512`):** 3-donor ensemble (`SmolLM3-3B-Base`, `Gemma-4-E2B` or `E4B`, `Qwen3.5-4B` or `9B`), `n_grid = 16`, `r_fit = 512`.
  - **Bundle B (`hula1b_native_g16_r512`):** Exact-8K-vocab trained 1B Hula teacher (`n_grid = 16`, `r_fit = 512`).
- **Scratch Iso-Token Reference Curve (~3 min H100):**
  - Run `Loop30` scratch NorMuon for just `20M` tokens logging `prose_code_bpb`, `reserved_bpb`, top-1/top-5 accuracy, and induction accuracy every `1M` tokens (`0M, 1M, 2M, ..., 20M`).
- **Re-score Phase-0 `Loop30` ceiling** on Bundle A & Bundle B to verify the sample-size & donor-quality jump before compiling the full zoo.

### Phase 2 — Full 8-Model Hula Zoo Step-0 Compilation & Leaderboard (`~20–25 min` on 1× H100, `~$1.30`)

- Implement clean modular compiler architecture under `shared/spectral_graft/zero_shot/`:
  - `core.py`: Universal GPA consensus, dual-organ tied embeddings, linear-transport + k-means SwiGLU solver, k-means MoE expert+router solver, partial-RoPE/NoPE multi-horizon + induction + bilinear attention solver, closed-loop replay engine, readout calibrator.
  - `eval_suite.py`: Unified 4-tier Step-0 evaluator (`prose_code_bpb`, Reserved, Top-k acc, induction battery, contrastive Lua/PrOntoQA, greedy `lua600`, generation gallery, `SpineCos`, `eff_rank`, depth sweeps, `Emp-1gram`/`Emp-2gram` baselines).
  - `adapters/`:
    - `dense_seq.py` → `Loop30` (1-pass & 2-pass), `ProbeLoop-50M`
    - `shrew.py` → `Shrew-16M` (narrow `d = 384` + 16-expert Micro-MoE)
    - `trapdoor_trunk.py` → shared `Prelude + Sync + Latch + exit_boundary + Coda` backbone
    - `chameleon.py` → `Chameleon-38M` (Chebyshev `K = 6` basis least-squares trajectory solver!)
    - `raptor.py` → `Mantis-Raptor` (64A + 64B two-gear MoE)
    - `kestrel.py` → `Kestrel-25M` (32-specialist FiLM modulation)
    - `firefly.py` → `Firefly-27M` (Kuramoto oscillator + NoPE phase binding + 32-exp MoE)
    - `gemma48.py` → `Gemma-48M` (Raw Layer-0 `F` copy vs Full-Width `d = 1,536` spectral graft `G-full`)
- **Deliverables:**
  1. Audited JSON artifact `docs/audits/zero_training_spectral_graft_zoo_v1.json` (all hashes, param counts, controls, paired bootstrap CIs, depth sweeps, raw generation gallery).
  2. Results report `docs/results/zero_training_spectral_graft_zoo.md` featuring:
     - **Master Step-0 Leaderboard** (8 models × Bundle A & Bundle B × controls, ranked by Prose+Lua BPB, Scratch-Token Equivalence, Top-1/Top-5 acc, Induction acc, and Contrastive Lua/PrOntoQA).
     - **Width-Scaling Curve (`d = 384 → 512 → 640 → 1,536`)** at Step 0.
     - **Depth-Scaling Curves at Step 0** (`Chameleon-38M` `L = 0..18` vs `basis0_only`/`reverse_tau`, `Mantis-Raptor` `R = 0..9`, `Kestrel-25M` `R = 0..12`, `Firefly-27M` `R = 0..9`, `Shrew-16M` `R = 1..6`, `Loop30` `P = 1..2`, `Gemma-48M` `P = 1..4`).
     - **Side-by-Side Raw Step-0 Generation Gallery** (so we can read actual zero-training prose & Lua output from each architecture!).

### Phase 3 *(Optional — Requires Separate Go Decision After Phase 2)*

- **Does Step-0 Zoo Performance Predict Trained Performance (and Should We Keep Free Headroom vs Max Step-0)?**
  - Promote the **top 2–3 zoo winners** (e.g., `Chameleon-38M`, `ProbeLoop-50M`, `Loop30`, `Gemma-48M`) to a compact **`50M`-token matched training probe** (`~30–45 min` H100) comparing `Scratch` vs `Max-Step0` (95% spine) vs `Headroom-Step0` (40% spine) to measure whether optimizing purely for Step 0 helps or hurts downstream optimization!

---

## Pre-Registered Falsification Criteria (What Would Prove Each Hypothesis Wrong)

1. **Step-0 Ceiling Failure:** If pushing `rank = 240+`, 100%-`d_ff` SwiGLU, and `250K` fit anchors fails to beat `Loop30` `v3` (`3.270` BPB) by at least `> 0.30` BPB — OR fails to beat the fit-anchor `Emp-2gram` baseline — then closed-form single-layer ridge compilation is fundamentally bottlenecked by representation linearity rather than capacity or sample size.
2. **Recurrent / Continuous-Depth Core Failure:** If `Chameleon-38M` (`L = 6, 9, 12`) does not strictly beat BOTH its own `L = 0` front-end AND its `basis0_only` / `reverse_tau` controls on identical weights (or if `Mantis-Raptor` / `Kestrel-25M` / `Firefly-27M` degrade monotonically as `R` increases above `0`), then compiled iterative cores are adding drift rather than executing multi-step donor computation.
3. **Cross-Tokenizer Bottleneck Check:** If Bundle B (exact-vocab Hula-1B donor) beats Bundle A (3B–9B cross-lab donors) by `> 0.50` BPB despite being `100×` smaller, then tokenizer mismatch (not compression or width) is the dominant barrier to strong zero-training models.
4. **Native-Width Copy vs Spectral Graft (`Gemma-48M`):** If raw Layer-0 copy (`F`) beats full-width spectral compilation (`G-full`) at Step 0, direct weight reuse outperforms trajectory compilation even at `d = 1,536`.

---

## Total Budget Summary

| Phase | Hardware | Est. Runtime | Est. Cost | Output |
|---|---|---:|---:|---|
| **Phase 0** *(Loop30 CPU Ceiling Lab)* | Local CPU | ~10 min compute | **$0.00** | 4-tier eval suite + Loop30 Step-0 ceiling ablations on cached & local-Hula bundles |
| **Phase 1** *(250K Anchor Capture + 20M Scratch Ref)* | 1× Modal H100 | ~20 min | **~$1.20** | Audited zero-leakage Bundle A (`crosslab_v2`) & Bundle B (`hula1b_native`) + `0M→20M` scratch curve |
| **Phase 2** *(8-Model Hula Zoo Benchmark)* | Local CPU + 1× H100 | ~20–25 min | **~$1.30** | Complete 8-model Step-0 leaderboard, width & depth scaling curves, generation gallery, JSON audit |
| **Total (Phases 0–2)** | | **~45 min H100** | **~$2.50** | End-to-end zero-training spectral-graft zoo study |
| **Phase 3** *(Optional 50M training follow-up)* | 1× Modal H100 | ~35–45 min | ~$2.50 | Only launched after reviewing Phase 2 results |
