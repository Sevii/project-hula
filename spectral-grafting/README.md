# Project Hula — Spectral Grafting

**Transferring cross-lab pretrained geometry and functional trajectories from multi-billion-parameter open models into tiny (`25M–50M`) tied-embedding Hula transformers at Step 0.**

Project Hula investigates how much pretraining quality, sample efficiency, and executable code capability can be bootstrapped into small custom-tokenizer (`8,192`-vocab) transformers by spectrally aligning and compiling representations from larger external models—without changing the recipient architecture, parameter count, or inference kernels. Our Stage-0 full-body compiler adapts and extends [`danveloper/stage0-spectral-graft`](https://github.com/danveloper/stage0-spectral-graft) for strictly tied embeddings, 100% cross-tokenizer coverage, and neuron-normalized Muon optimization.

> **TL;DR (Latest — 31 Dec 2026):**
> Our best tied Stage-0 recipe, **`G_v2_wide_rsmuon`** on `Loop30` Stage 1 (`29.4M` exact params), combines an 8-layer closed-form cross-lab Stage-0 spine (`SmolLM3-3B-Base` + `Gemma-4-E2B` + `Qwen3.5-4B`) with row-normalized 384-dim orthogonal free consensus embeddings, equalized `1.00 / 1.00` `final_norm`, a low `b0 = 5.0` ballast rail, live free-complement residual paths, and `RailSafeNorMuonAdamW`.
> - **At 100M tokens ([report](../docs/results/loop30_stage0_v2_screen.md)):** Beat matched Scratch NorMuon (`S_rsmuon`) by **`+4.02%` Prose+Lua BPB** (`+4.17%` `wloss_no_pqa`, `+7.79%` reserved BPB), beat 384-dim Emb-Only NorMuon (`E384_rsmuon`) by **`+1.92%`**, beat its exact matched shuffled control by **`+4.78%`**, and crossed Scratch AdamW's 100M Prose+Lua in **`39.9M` tokens (`2.51×`)**.
> - **At 300M tokens ([report](../docs/results/loop30_stage0_300m_v2.md)):** Held **`+3.18%` Prose+Lua BPB** (`+3.05%` `wloss_no_pqa`) over Scratch NorMuon and **`+0.91%`** over `E384_rsmuon` (re-expanding during WSD cooldown), lifted exact-match **Lua 5.4 execution by `+60%` relative (`48/600` vs `30/600`, `+3.00 pp`, 95% CI `[+1.17, +4.83]`)**, and maintained permanent spine integration (`SpineCos = +0.442`, `KO = 9.25× / 18.76×`, `eff_rank = 149.7`, `0.00000` rail drift).
> - **300M Follow-up Transfer, SFT & Stage-2 Plasticity ([report](../docs/results/loop30_stage0_300m_followup.md)):** Passed the pre-registered `1,086`-pair disjoint Lua confirmation gate vs `E384` (**`+1.56 pp`, 95% CI `[+0.65, +2.58]`**; full `1,200`: `105 vs 83 E / 69 S`), beat `E384` (`3.5×`) and `S` (`10.5×`) on `1,200` identical-first-lookup pointer pairs (`21 vs 6 / 2`), **cut catastrophic forgetting under plain AdamW SFT by `2.3×–3.2×`** (`+20.20%` Prose+Lua BPB vs `E384_sft`), and extracted **`2.75×` larger Pass-2 BPB lift** (`+1.46%` vs `+0.53%` `S`) in Loop30 Stage 2.
> - **Stage-0 v3 Campaign — Mechanism Controls, `G_v3` Induction Compiler & Fresh-Seed 300M ([report](../docs/results/loop30_stage0_v3_campaign.md)):** In Phase 1 (`8` arms × `100M` + SFT, seed `1729`), our strongest rail-free `E512_dual_emb` jumped to `1.20058` yet still trailed `G` (`advance = True`) and suffered `+16.9%` SFT forgetting vs `+1.6%–+3.5%` for `G`; same-token shuffle and linear-interpolation controls matched `G_v2_wide` on 100M BPB and SFT stability, proving the anchor comes from compiling a working Step-0 `H_0 → H_L` body. In Phase 2 (**fresh seed `1730`, `300M` + 500-step SFT**), **`G_v3_best`** (multi-horizon `delta=1,2,4,8,16` + closed-form asymmetric induction heads + `n_proto=512`) replicated `G`'s 300M win over Scratch (**`+2.48%` Prose+Lua `[+1.94, +3.15]`**, `lua1200` `93 vs 58`, **`+23.33%` post-SFT Prose+Lua** [`+9.5%` vs `+39.3%` drift]) and beat `G_v2_wide` significantly on identical-first-lookup pointer chasing (**`19 vs 7`, `+1.00 pp [+0.25, +1.83]`**; 2-hop `11 vs 1`) and post-SFT retention (**`+0.76% [+0.32, +1.25]`**).
> - **Zero-Training ("From Zero") Spectral Grafting Across the 8-Model Hula Zoo ([report](../docs/results/zero_training_spectral_graft_zoo.md)):** Compiling **100% of weights in closed form (0 gradient steps)** across 8 architectures (`16.6M–50.1M`, `d = 384 → 1,536`) with `190K` zero-leakage fit tokens and strict `future_peek_bytes = 0` pushed **`ProbeLoop-50M` (`2.2004` P+L BPB, `11.54M` scratch-token eq, `21.8%` Lua Top-1)**, **`Loop30` (`2.2685`, `9.87M` eq)**, and **`Chameleon-38M` (`2.2980`, `9.15M` eq)** past `Emp_2gram` (`2.7154`) by up to **`-0.515` BPB** with valid Step-0 Lua generation (`end\nfunction get(t) return true end`). Confirmed **cross-tokenizer friction** as the #1 external-donor bottleneck (`-0.56` to `-0.68` BPB exact-vocab vs 3B–4B cross-lab), proved **`Gemma-48M` spectral compilation crushes raw Layer-0 copy `F` (`-0.92` to `-1.47` BPB)**, and proved **`Chameleon-38M`'s `K = 6` Chebyshev basis executes real depth-varying trajectories at Step 0** (`3.079` vs `3.132` compiled-`L0`, `3.402` `reverse_tau`, `5.146` `basis0_only`).

---

## Experimental Arc & Findings

All experiments share the same falsification-first discipline: exact data-cursor and seed matching, matched shuffled/spectrum controls, strict fit-only calibration (zero train/val leakage), and machine-readable SHA-256 audit trails under [`docs/audits/`](../docs/audits/).

### Summary Across All Four Phases

| Phase | Experiment | Recipient | Horizon | Primary Result | Decision / Takeaway | Report |
|---|---|---|---:|---|---|---|
| **1. Post-hoc edits** | External embedding rotations (`Qwen`, `Nemotron`, `Inkling`) | 4× frozen 1B Hula models | 0 (frozen) | All 12/12 pairs beat shuffle, **0/12** beat untouched checkpoint (`+0.17–5.74%` PPL) | **Stop post-hoc edits.** Graft at Step 0 before co-adaptation locks in. | [external_graft_screen.md](../docs/results/external_graft_screen.md) |
| **1. Cycle compression** | Raptor M5 9→6 cycle linear pool correction | `Mantis-Raptor` (`50.1M`) | 0 (frozen) | `42/200` long pairs vs `40/200` shuffled and `83/200` 9-cycle | **Stop.** Linear shortcut misses multi-hop iterative computation. | [spectral_graft_results.md](../docs/results/spectral_graft_results.md) |
| **2. Single-donor init** | Qwen3.5-4B 128d shorter-schedule & spectrum controls | `Kestrel-25M` (`25.2M`) | 80M–100M | **90M Qwen beat 100M scratch** (`+1.52%` BPB, `+1.01%` Prose+Lua); 80M missed | Promising `10%` position saving; needs multi-seed replication. | [kestrel25_graft_bc.md](../docs/results/kestrel25_graft_bc.md) |
| **2. Width & FFN sweeps** | Qwen & Gemma 4 E2B (`128/256/512`), Gemma Prelude+Sync FFN | `Kestrel-25M` (`25.2M`) | 100M | `512d` beat `128d` on Prose+Lua for both donors (`+3.07–3.22%`); FFN gain came from PrOntoQA text | Wider embeddings help Prose+Lua; isolated FFN projection didn't beat shuffled FFN on Prose+Lua. | [qwen_width](../docs/results/kestrel25_qwen_width.md) · [gemma_width](../docs/results/kestrel25_gemma_base_width.md) · [gemma_ffn](../docs/results/kestrel25_gemma_ffn.md) |
| **2. Longer horizon** | Qwen3.5-4B 128d persistence screen | `Kestrel-50M` (`50.5M`) | 300M | `+4.51%` overall BPB (`+1.57%` Prose+Lua), but Lua exec `71/600` vs `82/600` scratch | Lead persists to 300M, but BPB gains did not guarantee Lua execution lift. | [kestrel50_qwen_300m.md](../docs/results/kestrel50_qwen_300m.md) |
| **2. Metric audit** | Retrospective PrOntoQA cohort & reasoning check | 19× `Kestrel-25M` runs | 100M | Frozen BPB sample had 105/105 `True` labels; balanced reasoning accuracy ~50% across all arms | **Adopted `recipient_eval.py`:** lead with **Prose+Lua BPB** & **`wloss_no_pqa`**; score 588-pair balanced PrOntoQA separately. | [kestrel25_prontoqa.md](../docs/results/kestrel25_prontoqa.md) |
| **3. Tied Stage-0 v1** | Full 8-layer tied Stage-0 + `RailSafeNorMuon` (`b0=22.6`, `fn_free=0.05`) | `Loop30` Stage 1 (`29.4M`) | 100M | `+7.52%` over shuffled `Gs_rsmuon` & `+14.49%` over `G_adamw`, but only `+0.35%` over `S_rsmuon` | **Diagnosed exact bottleneck:** 200× readout gain gap (`KO_free = 1.02×`) + `b0 = 22.6` damping caused `-7.75%` drag. | [loop30_stage0_screen.md](../docs/results/loop30_stage0_screen.md) |
| **4. Tied Stage-0 v2** | **`G_v2_wide_rsmuon`** (equalized `fn=1.0`, `b0=5.0`, live free body, 384d free emb) | `Loop30` Stage 1 (`29.4M`) | 100M | **`+4.02%`** Prose+Lua vs `S_rsmuon`, **`+1.92%`** vs `E384_rsmuon`, **`+4.78%`** vs `Gs_v2_wide` | **Breakthrough:** drag cut `-7.75% → -0.80%`; balanced 50/50 dual-organ knockout (`8.45× / 7.49×`). All gates pass. | [loop30_stage0_v2_screen.md](../docs/results/loop30_stage0_v2_screen.md) |
| **4. 300M Persistence** | **`G_v2_wide_rsmuon`** vs `E384_rsmuon` vs `S_rsmuon` | `Loop30` Stage 1 (`29.4M`) | 300M | **`+3.18%`** Prose+Lua vs `S_rsmuon`, **`+0.91%`** vs `E384`, **Lua `48/600` vs `30/600` (`+60%` rel)** | **Confirmed at 3× budget:** strictly positive Lua execution CI `[+1.17, +4.83] pp`; lead widened during cooldown. | [loop30_stage0_300m_v2.md](../docs/results/loop30_stage0_300m_v2.md) |
| **5. 300M Follow-Up & Plasticity** | 1,200-pair Lua + 1,200 ptr stress + 4-arm SFT + 6-arm FLOP-matched Stage 2 | Saved 300M `S`, `E384`, `G` | +0M / SFT / +50–74M | Primary Lua **`+1.56 pp`** vs `E` `[+0.65, +2.58]`; ptr `21 vs 6/2`; SFT **`+20.2%` P+L** vs `E` (`3.2×` less forgetting); Pass-2 lift **`+1.46%`** vs `+0.53%` S | **Broader transfer + drop-in AdamW SFT anti-forgetting breakthrough;** exposed `lua_key` saturation in finite v3 Lua families. | [loop30_stage0_300m_followup.md](../docs/results/loop30_stage0_300m_followup.md) |
| **6. Stage-0 v3 Campaign** | 8-arm 100M mechanism/v3 screen (`1729`) + 3-arm 300M fresh-seed (`1730`) + SFT | `Loop30` Stage 1 (`29.4M`) | 100M + 300M | **`G_v3_best`** (`multi_horizon_induction`): **`+2.48%`** P+L vs `S` (`1730`), **`19 vs 7` ptr** vs `G_v2` (`[+0.25, +1.83]`), **`+9.5%` vs `+39.3%`** SFT drift; `E512` still forgot `+16.9%` | **Multi-seed replicated + new `G_v3` default;** mechanism controls proved Step-0 `H_0→H_L` body (not intermediate layers) drives anti-forgetting. | [loop30_stage0_v3_campaign.md](../docs/results/loop30_stage0_v3_campaign.md) |
| **7. Zero-Training Zoo** | Full-width 100%-`d_ff` closed-form compilation across 8 architectures (Bundle A cross-lab + Bundle B exact-8K Hula-1B) | 8 Hula Zoo models (`16.6M–50.1M`) | **0 (Step 0)** | **`ProbeLoop-50M` `2.2004` P+L (`11.54M` scratch eq)**, `Loop30` `2.2685` (`9.87M`), `Chameleon` `2.2980` (`9.15M`); 6/8 beat `Emp_2gram` (`2.7154`); `Gemma-48M` `G-full` beat raw copy `F` by **`-1.47` BPB** | **Proved zero-step LM capability (`11.5M` eq), width scaling (`384→640`), Chebyshev causal depth, and cross-tokenizer lag (`-0.56` to `-0.68` BPB) as #1 external-donor bottleneck.** | [zero_training_spectral_graft_zoo.md](../docs/results/zero_training_spectral_graft_zoo.md) |

---

## How `G_v2_wide_rsmuon` Works

Our winning recipe compiles **all 8 transformer blocks and the tied embedding table** of `Loop30` Stage 1 (`29,368,832` exact params, `d_model = 512`, `d_ff = 1536`, `V = 8192`) in ~18 seconds from pre-captured donor bundles, requiring zero architectural changes:

1. **Cross-Lab Multi-Donor Consensus (`100%` Vocab Coverage):**
   - Captures 3 ungated base donors across distinct labs and architectures: [`HuggingFaceTB/SmolLM3-3B-Base`](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base), [`google/gemma-4-E2B`](https://huggingface.co/google/gemma-4-E2B), and [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B).
   - Maps all `8,192` Hula vocabulary tokens with **0 fallbacks** (`~7,800` byte-exact matches + `~380` subword-averaged pieces + `8` special tokens) on 118 original zero-leakage anchor passages interleaved across prose, Lua 5.4, reasoning rules, and math/code ([`hula_anchors.py`](../shared/spectral_graft/hula_anchors.py)).
   - Aligns donor trajectories with Fit-Wide Generalized Procrustes Analysis (`r_fit = 384 → rank = 96`, achieving **`73.54%` held-out shared variance**).

2. **Tied Residual-Stream Partition (`dual_tied`) + Wide Orthogonal Free Embeddings (`wide`):**
   ```text
   d_model = 512 columns of strictly tied tok_emb [8192, 512]:
   ┌──────────────┬───────────────┬───────────────────────────────────┬──────┬──────┐
   │  [0 : 96)    │  [96 : 192)   │            [192 : 510)            │ 510  │ 511  │
   │ Input Spine  │ Readout Head  │     318 Free Complement Dims      │ Bias │ Rail │
   │  (tok_emb_u) │  (lm_head_u)  │ [192:480): row-normed GPA [96:384)│ logP │ b0=5 │
   └──────────────┴───────────────┴───────────────────────────────────┴──────┴──────┘
   ```
   - **Closed-form block compilation ([`stage0_loop30.py`](../shared/spectral_graft/stage0_loop30.py)):** Compiles RoPE positional/content attention heads (`wq, wk, wv, wo`) and error-weighted SwiGLU prototype + pass-through MLPs (`w_gate, w_up, w_down`) layer-by-layer via strictly fit-only FP64 ridge regression, dropping unseen Step-0 Prose+Lua BPB from `4.061` (scratch) to **`3.295`** (`SpineCos = +0.783`).
   - **Eliminating v1's structural drag (`v2`):**
     - **Equalized `final_norm` (`1.00 / 1.00`):** Pre-estimates Layer-7 RMS before compiling Layers 0–7 so `out_emb_std` and `bias_emb_std` yield `final_norm[readout] ≈ 1.0`, matching `final_norm[free] = 1.0` (removing v1's 200× readout bottleneck).
     - **Low-ballast rail (`b0 = 5.0`, `univ_scale 1→4`, `c_bias_target = 0.25 * b0`):** Cuts Layer-0 ballast RMSNorm suppression dramatically compared to `b0 = √512 = 22.63`.
     - **Live free-complement body (`free_out_std = 0.005`):** Fits spine `wo` strictly on spine value channels and initializes `wo[free, free_v]` and `w_down[free, cur_end:]` at Loop30's depth-scaled residual std (`0.02 / √16 = 0.005`), waking up all ~1,000 unused SwiGLU neurons on Step 1.
     - **Row-normalized wide free consensus embeddings (`wide`):** Fills `[192:480)` with orthogonal GPA embedding dims `[96:384)` row-normalized to `std = 0.05` (zero self-norm logit bias at Step 0, full 384-dim semantic prior across both organs).

3. **Rail-Safe NorMuon Optimization ([`rail_safe_muon.py`](../shared/spectral_graft/rail_safe_muon.py)):**
   - Slices off the two rail columns/rows (`510:512`) before Newton-Schulz orthogonalization so rail gradients never bleed into orthogonalized updates.
   - Applies NorMuon per-output-row variance normalization (at Moonlight `0.2` RMS), freezes the ballast rail `d_star = 511` (`0.00000` drift through 300M tokens), scales rail-input AdamW LR by `1 / (2√d_model)`, and warms up the grafted spine slice over the initial warmup window.

---

## Key Headline Tables (Loop30 Stage-0 v1 → v2 → 300M)

### 100M v1 vs v2 Progression (Seed `1729`, Pinned `kestrel_v3`)

| Arm | Prose+Lua BPB | `wloss_no_pqa` | Reserved BPB | Gain vs `S_rsmuon` | `SpineCos` | `eff_rank` | KO (`spine` / `free`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S_adamw` (v1 Scratch AdamW) | 1.34523 | 2.66408 | 1.24771 | −8.01% | −0.009 | 128.1 | 2.12× / 15.10× |
| `G_adamw` (v1 Stage-0 + AdamW) | 1.45649 | 2.91020 | 1.33489 | −16.94% | +0.471 | 50.0 | 191.1× / 1.01× |
| `S_rsmuon` (v2 Scratch NorMuon) | 1.24548 | 2.47723 | 1.18937 | — | −0.000 | 142.6 | 2.11× / 14.06× |
| `E384_rsmuon` (384d Emb-Only) | 1.21883 | 2.41485 | 1.16301 | +2.14% | −0.010 | 154.4 | 11.56× / 5.64× |
| `G_rsmuon` (v1 Stage-0, `b0=22.6`) | 1.24542 | 2.46932 | 1.13796 | +0.35% *(vs v1 S)* | +0.403 | 120.8 | 347.7× / **1.02×** |
| `Gs_rsmuon` (v1 Shuffled) | 1.34669 | 2.65647 | 1.25720 | **−7.75%** *(vs v1 S)* | −0.004 | 85.1 | 249.3× / 1.13× |
| `G_v2_rsmuon` (v2 Stage-0) | 1.20416 | 2.39344 | 1.12126 | **+3.32%** | **+0.478** | 117.2 | 21.46× / 5.15× |
| **`G_v2_wide_rsmuon`** (v2 + 384d) | **1.19545** | **2.37381** | **1.09670** | **+4.02%** | **+0.476** | **149.1** | **8.45× / 7.49×** |
| `Gs_v2_wide_rsmuon` (v2 Shuffled) | 1.25546 | 2.48486 | 1.17530 | **−0.80%** | +0.031 | 115.2 | 1.69× / 57.82× |

### 300M Persistence & Exact-Match Lua Execution (Seed `1729`, `300,056,576` Positions)

| Arm | Prose+Lua BPB | Prose BPB | Lua BPB | `wloss_no_pqa` | Lua Pairs (`side`) | `table_pointer` | `lua_builtins` | `SpineCos` | `eff_rank` | KO (`spine` / `free`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_rsmuon` | 1.12420 | 1.24808 | 0.93393 | 2.22975 | 30/600 (188) | 2/100 | 14/100 | −0.012 | 136.8 | 2.08× / 11.22× |
| `E384_rsmuon` | 1.09845 | 1.22442 | 0.90498 | 2.17883 | 40/600 (213) | 1/100 | 21/100 | −0.006 | 147.2 | 21.38× / 6.57× |
| **`G_v2_wide_rsmuon`** | **1.08841** | **1.21610** | **0.89228** | **2.16173** | **48/600 (234)** | **9/100** | **25/100** | **+0.442** | **149.7** | **9.25× / 18.76×** |

- **Iso-loss crossings vs 300M `S_rsmuon`:** `G_v2_wide_rsmuon` matched 300M Scratch NorMuon Prose+Lua at **`252.5M` (`1.19×`)** and overall BPB at **`127.1M` (`2.36×`)** (versus `260.6M` / `199.1M` for `E384_rsmuon`).
- **Cooldown re-expansion:** Between `230M` and `300M`, `G_v2_wide_rsmuon`'s Prose+Lua lead expanded from `+2.45% → +3.18%` over `S_rsmuon` and from `+0.28% → +0.91%` over `E384_rsmuon`.

---

## Six Practical Lessons Learned

1. **Graft at Step 0, not post-hoc.** Rotating frozen embeddings in already-converged 1B checkpoints never beat the untouched checkpoint across 12/12 pairs; Step-0 grafting lets the optimizer co-adapt around the donor geometry.
2. **Always measure Dual-Organ Knockout (`del_spine` vs `del_free`) and a matched shuffled control.** Without them, v1's `+0.35%` result over `S_rsmuon` would have looked like a dead end—when in reality a `+7.52%` functional transfer signal was hidden behind a `-7.75%` structural handicap caused by a 200× readout bottleneck (`KO_free = 1.02×`).
3. **Never starve the free complement at readout or inside RMSNorm.** Equalizing `final_norm` (`1.00 / 1.00`), lowering ballast `b0` (`22.6 → 5.0`), and giving unused free residual paths small nonzero init (`0.005`) immediately unlocked full rank (`eff_rank = 149.7 > scratch 136.8`) and balanced dual-organ synergy (`KO = 9.25× / 18.76×`).
4. **Wide 100%-mapped embeddings (`E384`) and Stage-0 trajectories are additive.** `E384_rsmuon` alone gained `+2.14%` (100M) / `+2.29%` (300M) over scratch with zero rails; combining row-normalized `[96:384)` orthogonal free consensus embeddings with the 8-layer Stage-0 spine beat both `E384_rsmuon` and `G_v2_rsmuon` cleanly.
5. **Optimizer compatibility is non-negotiable.** Plain AdamW failed (`-8.27%`) and vanilla Muon exploded Step-1 loss (`4.47 → 7.63`) on a ballasted tied model; `RailSafeNorMuonAdamW` rescued Stage-0 by `+14.49%` Prose+Lua and held rail drift at exact `0.00000` through 300M tokens.
6. **Lead with Prose+Lua BPB, `wloss_no_pqa`, and executable benchmarks.** Synthetic PrOntoQA text BPB can swing overall BPB by several percent even while balanced reasoning accuracy sits at 50% chance.

---

## Code, Reports, Audits & Related Links

### Core Library (`shared/spectral_graft/`)
- [`stage0_loop30.py`](../shared/spectral_graft/stage0_loop30.py) — Pure PyTorch/NumPy Fit-Wide GPA, 100% vocab mapping, local/HF donor capture, tied Loop30 Stage-0 v1/v2 compiler, `emb_only`, and length-matched shuffled controls
- [`rail_safe_muon.py`](../shared/spectral_graft/rail_safe_muon.py) — `RailSafeNorMuonAdamW` (rail-isolated Newton-Schulz, NorMuon row-variance normalization, rail-input LR scaling, spine warmup, optional `rail_freeze_steps`)
- [`diagnostics.py`](../shared/spectral_graft/diagnostics.py) — `SpineCos` retention, `dial_resid_pct`, effective rank, rail drift, and Dual-Organ Knockout (`intact`, `del_spine`, `del_free`)
- [`hula_anchors.py`](../shared/spectral_graft/hula_anchors.py) — 118 original zero-leakage anchor passages across prose, Lua 5.4, reasoning rules, and code/math
- [`recipient_eval.py`](../shared/spectral_graft/recipient_eval.py) & [`prontoqa.py`](../shared/spectral_graft/prontoqa.py) — Unified Hula promotion rule (Prose+Lua BPB, `wloss_no_pqa`, Lua execution CI, and 588-pair balanced PrOntoQA scorer)
- [`initialization.py`](../shared/spectral_graft/initialization.py), [`cohorts.py`](../shared/spectral_graft/cohorts.py), [`comparison.py`](../shared/spectral_graft/comparison.py), [`compression.py`](../shared/spectral_graft/compression.py), [`pilot.py`](../shared/spectral_graft/pilot.py), [`rules.py`](../shared/spectral_graft/rules.py) — Earlier Kestrel/Raptor spectral init, cohorts, and bootstrap CI utilities

### Runners & Tests
- [`scripts/loop30_stage0_worker.py`](../scripts/loop30_stage0_worker.py) & [`scripts/modal_loop30_stage0.py`](../scripts/modal_loop30_stage0.py) — Reusable donor capture (`hula-stage0-donor-bundles`), CPU preflight, and matched 100M / 300M Modal H100 screens
- [`scripts/verify_loop30_stage0_cpu.py`](../scripts/verify_loop30_stage0_cpu.py) — Local CPU Step-0 verification on real 1B Hula checkpoints
- [`scripts/probe_external_grafts.py`](../scripts/probe_external_grafts.py), [`scripts/kestrel_bc.py`](../scripts/kestrel_bc.py), [`scripts/kestrel_width.py`](../scripts/kestrel_width.py), [`scripts/kestrel_ffn.py`](../scripts/kestrel_ffn.py), [`scripts/kestrel50_graft.py`](../scripts/kestrel50_graft.py), [`scripts/audit_kestrel_prontoqa.py`](../scripts/audit_kestrel_prontoqa.py) — Earlier Kestrel & frozen-probe runners
- [`tests/test_loop30_stage0.py`](../tests/test_loop30_stage0.py), [`tests/test_graft_recipient_eval.py`](../tests/test_graft_recipient_eval.py), [`tests/test_kestrel_graft.py`](../tests/test_kestrel_graft.py), [`tests/test_kestrel50_graft.py`](../tests/test_kestrel50_graft.py), [`tests/test_external_grafts.py`](../tests/test_external_grafts.py), [`tests/test_raptor_compression.py`](../tests/test_raptor_compression.py)

### Research Notes, Plans & Audited JSON Artifacts
- **Complete One-File Report (All 7 Phases):** [`docs/results/spectral_grafting_complete_report.md`](../docs/results/spectral_grafting_complete_report.md)
- **Master note (v2 era):** [`docs/results/spectral_graft_findings.md`](../docs/results/spectral_graft_findings.md)
- **Zero-Training Zoo:** [8-Model Step-0 Zoo Benchmark](../docs/results/zero_training_spectral_graft_zoo.md) ([audit](../docs/audits/zero_training_spectral_graft_zoo_v1.json) · [plan](../plans/zero_training_spectral_graft_zoo.md) · [compiler](../shared/spectral_graft/zero_shot/))
- **Loop30 Stage-0 reports:** [v1 100M](../docs/results/loop30_stage0_screen.md) ([audit](../docs/audits/loop30_stage0_screen_v1.json)) · [v2 100M](../docs/results/loop30_stage0_v2_screen.md) ([audit](../docs/audits/loop30_stage0_screen_v2.json)) · [v2 300M](../docs/results/loop30_stage0_300m_v2.md) ([audit](../docs/audits/loop30_stage0_300m_v2.json)) · [300M Follow-Up & Plasticity](../docs/results/loop30_stage0_300m_followup.md) ([audit](../docs/audits/loop30_stage0_300m_followup_v1.json)) · [Stage-0 v3 Campaign (Phase 1 & 2)](../docs/results/loop30_stage0_v3_campaign.md) ([p1 audit](../docs/audits/loop30_stage0_v3_phase1_v1.json) · [p2 audit](../docs/audits/loop30_stage0_v3_phase2_300m_s1730_v1.json))
- **Kestrel & Raptor reports:** [PrOntoQA audit](../docs/results/kestrel25_prontoqa.md) ([audit](../docs/audits/kestrel25_prontoqa_v1.json)) · [Kestrel-25M B/C](../docs/results/kestrel25_graft_bc.md) ([audit](../docs/audits/kestrel25_h100_bc_v1.json)) · [Qwen widths](../docs/results/kestrel25_qwen_width.md) ([audit](../docs/audits/kestrel25_qwen_width_v1.json)) · [Gemma base widths](../docs/results/kestrel25_gemma_base_width.md) ([audit](../docs/audits/kestrel25_gemma_base_width_v1.json)) · [Gemma FFNs](../docs/results/kestrel25_gemma_ffn.md) ([audit](../docs/audits/kestrel25_gemma_ffn_v1.json)) · [Kestrel-50M 300M](../docs/results/kestrel50_qwen_300m.md) ([audit](../docs/audits/kestrel50_qwen_300m_v1.json)) · [Frozen checkpoint edits](../docs/results/external_graft_screen.md) ([audit](../docs/audits/external_graft_screen_v1.json)) · [Raptor & multi-donor](../docs/results/spectral_graft_results.md)
- **Plans:** [`plans/external_spectral_initialization.md`](../plans/external_spectral_initialization.md) · [`plans/spectral_graft_experiments.md`](../plans/spectral_graft_experiments.md) · [`plans/loop30_gemma48_100m.md`](../plans/loop30_gemma48_100m.md)
- **Recipient architectures:** [`models/loop30/README.md`](../models/loop30/README.md) · [`models/kestrel25/README.md`](../models/kestrel25/README.md) · [`models/mantis_raptor/README.md`](../models/mantis_raptor/README.md)

### External References & Donors
- Upstream inspiration: [`danveloper/stage0-spectral-graft`](https://github.com/danveloper/stage0-spectral-graft)
- Cross-lab Stage-0 base donors: [`HuggingFaceTB/SmolLM3-3B-Base`](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) · [`google/gemma-4-E2B`](https://huggingface.co/google/gemma-4-E2B) · [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)
- Additional embedding donors probed: [`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) · [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

---

## Reproducing the Loop30 Stage-0 v2 Experiments

```bash
# 1. Run CPU unit tests (fit-only bit-invariance, equalized final_norm, RailSafeNorMuon, Lua scorer)
.venv/bin/pytest tests/test_loop30_stage0.py tests/test_graft_recipient_eval.py models/loop30/tests/

# 2. Local CPU Step-0 verification on local Hula checkpoints (no GPU required)
.venv/bin/python -m scripts.verify_loop30_stage0_cpu

# 3. Capture & cache the 3 HF donor bundles once on Modal (~3 min on 1x H100 -> hula-stage0-donor-bundles)
.venv/bin/modal run scripts/modal_loop30_stage0.py --mode capture

# 4. Run CPU preflight + 5-arm 100M v2 H100 screen (~28 min on 1x H100)
.venv/bin/modal run scripts/modal_loop30_stage0.py --mode check --preset v2
.venv/bin/modal run --detach scripts/modal_loop30_stage0.py --mode train --preset v2

# 5. Run 3-arm 300M persistence & Lua execution H100 screen (~38 min on 1x H100)
.venv/bin/modal run --detach scripts/modal_loop30_stage0.py --mode train --preset v2_300m
```

---

## Open Questions & Next Steps

The [follow-up review and experiment plan](next-experiments.md) breaks down the 300M Lua gains by program type, compares time to the same BPB and proposes controls for donor trajectories, token alignment and cooldown.

1. **Multi-seed & shorter finished schedules:** All Loop30 Stage-0 runs used seed `1729`. Replicating `G_v2_wide_rsmuon` vs `S_rsmuon` on fresh seeds and testing finished shorter schedules (e.g., `240M` vs `300M` scratch) will directly verify wall-clock/dollar pretraining savings.
2. **1B pretraining and [Loop30 Stage 2](../models/loop30/README.md) recurrence transfer.** Use the saved 300M graft, embedding-only and scratch weights (volume `hula-loop30-stage0-screen/5d68ddee79e54c2d910ca4f213d9bfdf/`) to test whether a second pass through the four-block core improves Lua execution and PrOntoQA reasoning more after grafting. Pair each with a compute-matched one-pass continuation.
3. **Porting Stage-0 v2 to Kestrel-25M/50M & Mantis:** Extending equalized `final_norm`, `b0 = 5.0`, live free body init, and row-normalized wide free consensus embeddings beyond `Loop30` reuses the exact same cached `hula-stage0-donor-bundles` volume.
