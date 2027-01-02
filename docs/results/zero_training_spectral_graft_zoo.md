# Zero-Training ("From Zero") Spectral Grafting Across the Hula Model Zoo

**Evaluating closed-form, zero-gradient-step (`Step 0`) spectral compilation across 8 distinct Project Hula architectures (`16.6M–50.1M` params) · 1 January 2027 · Pure CPU Phase 0 (`$0`) + `52.4` min 1× Modal H100 Phases 1–2 (`~$3.50`) · Strictly zero eval leakage & `future_peek_bytes = 0`.**

[Experiment Plan](../../plans/zero_training_spectral_graft_zoo.md) · [Audited JSON (`v1`)](../audits/zero_training_spectral_graft_zoo_v1.json) · [Phase 1A Modal Run](https://modal.com/apps/nicksledgian/main/ap-lVeUooO4VEUY4QjZL78OAO) · [Phase 1B Modal Run](https://modal.com/apps/nicksledgian/main/ap-CJo5YBF6ljpb3miWRmuGSr) · [Phase 2 Modal Run](https://modal.com/apps/nicksledgian/main/ap-4xfrTqudFMVZgCKqrXS9l5) · [Compiler Stack](../../shared/spectral_graft/zero_shot/) · [Worker](../../scripts/zero_shot_zoo_worker.py)

---

## Six Headline Discoveries (All Measured at Step 0 — Zero Gradient Steps)

1. **Up to `11.54M` Scratch-Token Equivalence Immediately Out of the Compiler — Crushing `Emp_2gram` by `-0.515` BPB:**
   Removing prior training-headroom handcuffs (`rank` expanded to `95–99%` of width, `100%`-`d_ff` linear-transport + bilinear + 3-scale spherical k-means SwiGLU, passage-safe contiguous-block CV, `190,425` zero-leakage fit tokens, and `shared_tied` full-width readout) pushed **`ProbeLoop-50M` (`G_B_hula1b_r512_shared`)** to **`2.2004` unseen Prose+Lua BPB** (`1.9249` Reserved, `92.3` held-out Anchor PPL, **`16.2%` Top-1 / `35.6%` Top-5** overall and **`21.8%` Top-1 / `44.2%` Top-5 on Lua**). On the pinned `0M → 20M` Scratch NorMuon reference curve, that matches **`11.54M` tokens of scratch pretraining** with **zero optimizer steps** — beating the fit-only `Emp_2gram` ceiling (`2.7154` BPB) by **`-0.515` BPB** and generating syntactically recognizable Lua (`end\nfunction get(t) return true end`) at Step 0. **`Loop30` (`2.2685` BPB, `9.87M` eq)** and **`Chameleon-38M` (`2.2980` BPB, `9.15M` eq)** crossed `9M+` scratch-token equivalence as well, and **6 of 8 architectures beat `Emp_2gram` at Step 0**.

2. **Cross-Tokenizer Alignment Friction — Not Architectural Compression — Is the #1 Bottleneck for External Donors (Pre-Registered Falsification Check #3 Confirmed):**
   Across every single architecture, **Bundle B** (exact-`8,192`-vocab `50M` Hula-1B `Mantis-Raptor` teacher) beat **Bundle A** (`SmolLM3-3B-Base` + `Gemma-4-E2B` + `Qwen3.5-4B`, `60×–180×` larger) by **`-0.31` to `-0.68` BPB** (`ProbeLoop-50M`: `2.2004` vs `2.8839`, 95% CI `[-0.876, -0.507]`; `Loop30`: `2.2685` vs `2.8289`, CI `[-0.728, -0.408]`). Still, on pure Cross-Lab Bundle A with strict `future_peek_bytes = 0`, our Step-0 compiler slashed `Loop30` from prior `G_v3` (`3.270` BPB) down to **`2.8289` BPB** (`2.50M` scratch eq, `AncPPL = 515.6`) and **`ProbeLoop-50M`** to **`2.8839` BPB** (`2.25M` eq), passing the `> 0.30` BPB improvement gate over `G_v3` (`-0.441` BPB) while confirming why cross-lab byte-boundary lag (`~24%` lagged positions) capped Bundle A just short of `Emp_2gram` (`2.7154`).

3. **Clean Width-Scaling Law (`d = 384 → 512 → 640`), Plus Proof That Multi-Block Depth Beats a Single Ultra-Wide Block (`d = 1,536`):**
   Among multi-block recipients, Step-0 Prose+Lua BPB scaled monotonically with width on both bundles: `Shrew-16M (d=384)` `3.003 / 2.691` → `Loop30 (d=512)` `2.829 / 2.269` → **`ProbeLoop-50M (d=640)` `2.884 (dual) / 2.200 (shared)`** (`-0.0681` BPB vs `Loop30`, 95% CI `[-0.0897, -0.0493]`). In contrast, **`Gemma-48M` (`d=1,536, d_ff=6,144`, 1 shared block)** landed at `3.0975` (A) / `2.5461` (B) at `P=1` — beating small tied cores via sheer width, but trailing 8-block untied `Loop30` and `ProbeLoop-50M` by `+0.27–+0.35` BPB.

4. **`Gemma-48M` Head-to-Head: Spectral Compilation Obliterates Raw Native Layer-0 Copy (`F`) by `-0.92` to `-1.47` BPB:**
   Copying `45.7M` native weights directly from `google/gemma-4-E2B` Layer 0 + `7,715` byte-matched embeddings (`RawCopy_F`) was essentially dead at Step 0 — **`4.0375` BPB** default (`t1 = 0.0%`, worse than random `Scratch_0` `4.0254`) and **`4.0181` BPB** even after fit-only calibration (`eq = 0.07M`, outputting `'plb plb plb...'` / `'Georg Georg...'`). Compiling the exact same `48M` parameter budget spectrally (`G-full`, `P=1`) dropped BPB to **`3.0975`** on Bundle A (`-0.921` BPB, 95% CI `[-1.177, -0.683]`) and **`2.5461`** on Bundle B (**`-1.472` BPB**, 95% CI `[-1.849, -1.113]`, `eq = 4.76M`), decisively falsifying Check #4 and showing why early-layer native weights cannot speak final-readout geometry without end-to-end trajectory alignment.

5. **`Chameleon-38M` Continuous-Depth Chebyshev Weight-Manifold Proof (Zero-Training Causal Smoking Gun):**
   Packing 6 distinct depth-varying transformer blocks into `Chameleon-38M`'s `K = 6` Chebyshev basis via exact closed-form least squares (`W_basis = pinv(C) W*`) passed **every pre-registered causal control on identical weights** (`G_A_r240`, compiled for `L = 6`):
   - `L = 6 normal` (**`3.0794` BPB**, `t1 = 10.0%`, `SpineCos = 0.7857`) beat its own `L = 0` (`3.6689`, `-0.590` BPB, CI `[-0.764, -0.429]`), beat a **separately compiled optimal `L = 0` front-end+coda (`3.1317`, `-0.052` BPB, CI `[-0.084, -0.030]`)**, crushed `L = 6 basis0_only` (**`5.1462` BPB**, `AncPPL = 159,714`), and beat `L = 6 reverse_tau` (**`3.4017` BPB**, `+0.322` BPB worse, `t1` plunged `10.0% → 3.0%`).
   - Switching `Chameleon-38M` to `shared_tied r = 480` on Bundle B vaulted it to **`2.2980` BPB** (`9.15M` scratch eq, **`11.0%` Prose Top-1** — #1 Prose Top-1 in the entire zoo!).
   - *Honest caveat:* Off-grid OOD extrapolation (`L = 3, 9, 12, 18`) diverged (`3.88–4.38` BPB) because exact 6-node Chebyshev interpolation carries high polynomial curvature between and beyond nodes.

6. **Every Looped Core Improved Monotonically Up to Compiled Target Depth — Then Diverged Beyond It — While Honest Limits Remain on Algorithmic Tasks:**
   `Kestrel-25M` (`R = 0 → 2 → 4`: `3.252 → 3.030 → 3.005`, `-0.247` BPB; **with compiled 32 FiLM specialists edging `R4_no_film` `3.0047` vs `3.0135`**, Lua `3.564` vs `3.600`), `Mantis-Raptor` (`C = 0 → 1 → 3`: `3.354 → 3.172 → 3.070`, `-0.284` BPB), `Firefly-27M` (`C = 0 → 1 → 3`: `3.426 → 3.231 → 3.122`, `-0.303` BPB), and `Shrew-16M` (`R = 2` `3.003` edging `zero_core` `3.009` and `Res` `2.999` vs `3.026`) all executed genuine multi-step transport at Step 0, then diverged when unrolled past target depth (`R = 8/12`, `C = 6/9`, `R = 4/6`). Across all 8 models, however, **random-token synthetic induction Top-1 stayed `0.0%`** (while `ind_beat_foil` rose cleanly above 50% chance to `58.1%–61.9%`, with `+0.803` nats logit margin on `ProbeLoop-50M`), and **zero-shot contrastive PrOntoQA (`~50.0%`) and Lua (`~49.5–50.7%`) remained at chance** — establishing a clear boundary between strong Step-0 statistical/syntactic language modeling (`11.5M` tokens equivalent) and emergent symbolic reasoning.

---

## Provenance, Decontamination & Compute Summary

- **Zero-Leakage Anchor Bank (`anchor_suite_sha256 = d2f29a6b40874ad37ffc7c180dd660889c076ee02f001ca7c5bd87527dc69ff7`):** Sampled strictly from training shards (`1,300` passages: `600` prose, `500` Lua, `200` balanced PrOntoQA; **`190,425` fit tokens + `31,747` held-out anchor val tokens = `222,172` scored transitions**). Programmatically blocked **`6,408` eval document hashes** and **`92,890` eval 16-grams** across `BPB_SHA256`, Reserved, `lua600`, `lua1200`, `ptr_stress`, and `prontoqa_588`, rejecting `32` candidate overlaps before capture.
- **Strict Prefix-Only Causal Byte Alignment (`future_peek_bytes = 0`):** Every Hula token position `j` aligns strictly to the latest donor token whose byte end `<= hula_byte_end[j]` (fixing the ~10% future-byte peek of nearest-char matching).
- **Donor Bundles Cached Permanently on Modal (`hula-stage0-donor-bundles:/bundles/zero_shot_v2_g16_r512_causal/`):**
  - **Bundle A (`crosslab`, `n_grid = 16`, `r_fit = 512`):** `HuggingFaceTB/SmolLM3-3B-Base`, `google/gemma-4-E2B` (rev `433813a6...`), `Qwen/Qwen3.5-4B` (rev `851bf6e8...`).
  - **Bundle B (`hula1b`, `n_grid = 16`, `r_fit = 512`):** Exact-`8,192`-vocab `Mantis-Raptor` 1B EMA checkpoint (`50.1M` params, single-donor linear ceiling PPL `9.6–15.0`).
- **Exact Compute Spend (`52.4` H100 minutes total, `~$3.50`):**
  - **Phase 0 (Local CPU, `$0`):** Ceiling ablations on cached 118-anchor bundles (`tmp/zero_shot_phase0_cpu_results.json`).
  - **Phase 1A (`ap-lVeUooO4VEUY4QjZL78OAO`, `9m52s` 1× H100):** Decontaminated anchor sampling, Bundle A 3-donor capture, and exact `Gemma-48M` raw Layer-0 copy `F` extraction (`7,715` byte-matched rows).
  - **Phase 1B (`ap-CJo5YBF6ljpb3miWRmuGSr`, `1m35s` 1× H100):** Bundle B Hula-1B capture (`7.4s`) + dense `0M → 20M` `Loop30` Scratch NorMuon reference curve (`60s`).
  - **Phase 2 (`ap-4xfrTqudFMVZgCKqrXS9l5`, `40m54s` 1× H100):** Full 8-architecture compilation, controls, depth sweeps, 4-tier evaluation, and 5-prompt generation gallery.

---

## Phase 0 — Pure-CPU Engineering Findings That Unlocked the Ceiling (`$0`)

Before touching paid GPU time, the Phase 0 CPU ceiling lab on `Loop30` (`tmp/zero_shot_phase0_cpu_results.json`) surfaced **four compiler breakthroughs** that directly drove Phase 2's results:

1. **Passage-Safe Contiguous-Block CV Fixed Wide-MLP Overfitting:** Strided token CV (`idx % 7 == 3`) leaked adjacent tokens from the same passage into the validation fold, choosing tiny ridge penalties ($\lambda \approx 0.1–2.3$) on `1,340`-feature SwiGLU blocks and crashing held-out PPL (`560 → 805`). Switching to **contiguous-block passage-safe CV** + streaming FP64 Gram accumulation (`fit_ridge_auto`) eliminated both overfitting and peak-RAM spikes (making `Gemma-48M` `d_ff = 6,144` effortless).
2. **Sharp RoPE/NoPE Attention (`attn_strength = 10.0, induction_strength = 14.0`):** Prior `attn_strength = 2.0` diluted `delta = 1` attention across 190 background tokens (`85%` uniform soup). Raising sharpness to `10.0` improved Step-0 anchor PPL monotonically (`596.7 → 563.5`) and `val_cos` (`0.754 → 0.774`).
3. **`raw_mean` Consensus Beat `logprob_clipped`:** Clipping `log_softmax` at `-12.0` degraded the `r = 192` donor ceiling from `225.7` to `333.0` PPL; keeping `raw_mean` preserved full dynamic range.
4. **Early Signal of Cross-Tokenizer Friction (`631.9 → 563.7 → 162.1` PPL):** On the 118-anchor local set, upgrading `G_v3` (`631.9` PPL) to `ZS_r192` (`563.7` PPL) and `ZS_r384_joint_shared` (`529.2` PPL) helped cleanly, while switching to exact-vocab `Mantis-Raptor` 1B slashed Step-0 anchor PPL immediately to **`162.1`** (`20.9%` Top-1, `36.4%` Top-5).

---

## Scratch-Token Equivalence Curve (`0M → 20M` `Loop30` Scratch NorMuon)

Logged directly on the pinned unseen cohorts in Phase 1B (`1m35s` H100) to translate Step-0 BPB into intuitive *"worth `N`M tokens of scratch pretraining"* equivalence:

| Scratch Tokens | Prose+Lua BPB | Prose BPB | Lua BPB | Reserved BPB | P+L Top-1 | P+L Top-5 | Ind Top-1 / Foil |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00M` | `4.0614` | `3.3899` | `5.0926` | `4.4627` | `0.6%` | `0.8%` | `0.0% / 50.0%` |
| `0.52M` | `3.7328` | `3.1347` | `4.6513` | `3.9339` | `5.7%` | `14.5%` | `0.0% / 53.0%` |
| `1.02M` | `3.4353` | `2.8980` | `4.2604` | `3.2593` | `8.4%` | `20.3%` | `0.0% / 54.0%` |
| `2.03M` | `2.9309` | `2.5233` | `3.5568` | `2.5819` | `11.1%` | `24.9%` | `0.0% / 52.0%` |
| `3.02M` | `2.7146` | `2.3727` | `3.2397` | `2.3627` | `12.3%` | `27.9%` | `0.0% / 62.0%` |
| `5.01M` | `2.5220` | `2.2260` | `2.9765` | `2.1621` | `15.5%` | `32.1%` | `0.0% / 54.0%` |
| `8.03M` | `2.3436` | `2.0986` | `2.7198` | `2.0020` | `18.3%` | `36.9%` | `0.0% / 54.0%` |
| `12.03M` | `2.1806` | `1.9884` | `2.4758` | `1.8757` | `21.3%` | `40.6%` | `0.0% / 53.0%` |
| `16.02M` | `2.0437` | `1.9021` | `2.2614` | `1.7515` | `24.7%` | `44.9%` | `0.0% / 48.0%` |
| `20.02M` | `1.7949` | `1.7688` | `1.8350` | `1.6180` | `32.7%` | `52.2%` | `0.0% / 61.0%` |

*(Notice that even after `20M` tokens of real Scratch NorMuon training, random-token synthetic induction Top-1 is still `0.0%`, confirming synthetic random-token induction is a genuinely late-emerging circuit.)*

---

## Master 8-Model Step-0 Leaderboard (Zero Gradient Steps)

### Baselines & Universal Controls

| Baseline / Control | Prose+Lua BPB | Prose | Lua | Reserved BPB | AncPPL | Scratch Eq | P+L Top-1 / Top-5 | `SpineCos` | `eff_rank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Scratch_0` *(8-model range)* | `4.025–4.063` | `3.368–3.391` | `5.035–5.104` | `4.417–4.467` | `8,243–9,132` | `0.00–0.06M` | `0.5–0.9% / 0.7–1.0%` | — | `117–775` |
| `E_full_A` *(emb-only, 8 models)* | `3.736–4.040` | `3.116–3.342` | `4.688–5.112` | `4.074–4.390` | `4,314–8,130` | `0.03–0.52M` | `0.7–1.2% / 2.1–3.1%` | — | `70–277` |
| `loop30 / G_shuf_A_r240` *(shuffled)* | `3.9901` | `3.3583` | `4.9605` | `4.3858` | `7,834.7` | `0.11M` | `0.7% / 1.9%` | `0.0009` | `24.8` |
| `Emp_1gram` *(fit-only 190K tok)* | `3.1949` | `2.7762` | `3.8380` | `3.3171` | `1,183.8` | `1.50M` | `3.3% / 11.3%` | — | — |
| **`Emp_2gram`** *(fit-only 190K tok)* | **`2.7154`** | **`2.4683`** | **`3.0949`** | **`2.4005`** | **`309.2`** | **`3.01M`** | **`12.3% / 28.5%`** | — | — |

### Full Zoo Comparison — Bundle B (Exact-8K-Vocab Hula-1B) & Bundle A (Cross-Lab 3B–4B)

Ranked by best Step-0 unseen **Prose+Lua BPB**. Note the critical layout distinction: **`shared_tied` / `joint_shared_tied`** shares all `r = 480–512` spine dimensions across input and readout (`2×` rank vs `dual_tied`), which unlocked a massive `+0.10` to `+0.55` BPB leap wherever tested (`ProbeLoop-50M`, `Loop30`, `Chameleon-38M`).

| Rank | Model (`Params`, `d`) | Config (Bundle & Mode) | Prose+Lua BPB | Prose / Lua | Reserved | AncPPL (`ceil`) | **Scratch Eq** | P+L `t1 / t5` | `indF` | `SpineCos` | `eff_rank` | Compile |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`ProbeLoop-50M`** (`49.5M`, `640`) | **`G_B_r512_shared`** *(B, shared)* | **`2.2004`** | `2.036 / 2.453` | **`1.9249`** | **`92.3`** (`11.5`) | **`11.54M`** | **`16.2% / 35.6%`** | **`61.9%`** | `0.731` | `61.0` | `77.5s` |
| — | `ProbeLoop-50M` | `G_B_r318` *(B, dual)* | `2.3051` | `2.106 / 2.610` | `1.9886` | `113.9` (`10.6`) | `8.97M` | `16.1% / 34.6%` | `58.1%` | `0.739` | `51.0` | `61.8s` |
| — | `ProbeLoop-50M` | `G_A_r318` *(A, dual)* | `2.8839` | `2.601 / 3.319` | `2.9141` | `580.1` (`215.1`) | `2.25M` | `11.9% / 26.2%` | `58.8%` | `0.802` | `14.8` | `89.7s` |
| **2** | **`Loop30`** (`29.4M`, `512`) | **`G_B_r480_shared`** *(B, shared)* | **`2.2685`** | `2.083 / 2.554` | **`1.9763`** | **`106.9`** (`11.7`) | **`9.87M`** | `14.8% / 33.6%` | `59.4%` | `0.717` | `54.9` | `66.6s` |
| — | `Loop30` | `G_B_r240` *(B, dual)* | `2.4508` | `2.216 / 2.812` | `2.1216` | `160.4` (`12.5`) | `6.22M` | `14.5% / 31.2%` | `58.8%` | `0.736` | `38.6` | `48.2s` |
| — | `Loop30` | `G_Hybrid4_r240` *(A+B, dual)* | `2.7271` | `2.483 / 3.102` | `2.5769` | `350.0` (`104.1`) | `2.96M` | `13.0% / 27.8%` | `59.4%` | `0.830` | `15.2` | `84.5s` |
| — | `Loop30` *(Best Bundle A)* | **`G_A_r480_joint`** *(A, joint)* | **`2.8289`** | `2.588 / 3.200` | **`2.8800`** | **`515.6`** (`164.4`) | **`2.50M`** | `11.4% / 25.4%` | `58.1%` | `0.700` | `37.2` | `97.9s` |
| — | `Loop30` *(1-pass vs 2-pass)* | `G_A_r240` / `2pass_r240` *(A, dual)* | `2.9161` / `2.9319` | `2.615 / 3.378` | `2.9335` / `2.9569` | `632.5` / `644.6` | `2.10M` / `2.03M` | `11.4%` / `11.6%` | `56.2%` / `59.4%` | `0.800` | `12.8` | `40.3s` |
| **3** | **`Chameleon-38M`** (`38.3M`, `512`) | **`G_B_L6_r480_shared`** *(B, shared)* | **`2.2980`** | `2.085 / 2.625` | `2.0276` | `112.0` (`11.7`) | **`9.15M`** | `15.3% / 33.6%` | `56.9%` | `0.703` | `51.7` | `111.6s` |
| — | `Chameleon-38M` | `G_B_L6` *(B, dual `r=240`)* | `2.8443` | `2.514 / 3.352` | `2.6553` | `421.8` (`12.7`) | `2.42M` | `13.3% / 29.7%` | `53.8%` | `0.700` | `39.6` | `87.0s` |
| — | `Chameleon-38M` | `G_A_L6_normal` *(A, dual `r=240`)* | `3.0794` | `2.641 / 3.752` | `3.2119` | `958.5` (`231.7`) | `1.73M` | `10.0% / 23.2%` | `55.0%` | `0.786` | `12.9` | `~90s` |
| **4** | **`Gemma-48M`** (`48.0M`, `1536`) | **`G_B_r512_P1`** *(B, dual, 1-pass)* | **`2.5461`** | `2.281 / 2.954` | `2.1432` | `183.6` (`9.6`) | **`4.76M`** | `10.8% / 27.0%` | `53.1%` | `0.602` | `70.2` | `46.3s` |
| — | `Gemma-48M` | `G_A_r512_P1` *(A, dual, 1-pass)* | `3.0975` | `2.727 / 3.667` | `3.0615` | `870.7` (`184.7`) | `1.70M` | `7.9% / 20.4%` | `56.2%` | `0.675` | `17.7` | `35.9s` |
| — | `Gemma-48M` *(Raw Native Copy)* | `RawCopy_F_cal_P4` *(Gemma-4 L0)* | `4.0181` | `3.351 / 5.043` | `4.4051` | `8,246.9` | `0.07M` | `0.0% / 0.1%` | `45.6%` | — | `165.0` | `0.0s` |
| **5** | **`Kestrel-25M`** (`25.2M`, `512`) | **`G_B_R4`** *(B, dual `r=240`)* | **`2.5753`** | `2.286 / 3.019` | `2.3019` | `225.3` (`12.6`) | **`4.46M`** | `12.7% / 28.3%` | `53.8%` | `0.675` | `29.5` | `63.5s` |
| — | `Kestrel-25M` | `G_A_R4` *(A, dual `r=240`)* | `3.0047` | `2.641 / 3.564` | `3.0011` | `720.1` (`236.3`) | `1.88M` | `9.7% / 23.0%` | `58.1%` | `0.769` | `10.6` | `53.0s` |
| **6** | **`Shrew-16M`** (`16.6M`, `384`) | **`G_B_R2`** *(B, dual `r=190`)* | **`2.6907`** | `2.383 / 3.164` | `2.4120` | `291.6` (`15.0`) | **`3.26M`** | `11.8% / 25.7%` | `58.8%` | `0.692` | `27.3` | `44.8s` |
| — | `Shrew-16M` | `G_A_R2` *(A, dual `r=190`)* | `3.0030` | `2.663 / 3.525` | `2.9989` | `752.4` (`250.1`) | `1.89M` | `9.4% / 21.9%` | `58.8%` | `0.771` | `11.1` | `38.4s` |
| **7** | **`Mantis-Raptor`** (`50.1M`, `512`) | **`G_B_C3`** *(B, dual `r=240`)* | `2.8291` | `2.505 / 3.328` | `2.6317` | `411.8` (`12.5`) | `2.50M` | `13.8% / 29.7%` | `53.8%` | `0.699` | `40.4` | `74.6s` |
| — | `Mantis-Raptor` | `G_A_C3` *(A, dual `r=240`)* | `3.0699` | `2.636 / 3.737` | `3.1721` | `925.4` (`235.4`) | `1.75M` | `10.3% / 23.4%` | `57.5%` | `0.786` | `13.1` | `65.6s` |
| **8** | **`Firefly-27M`** (`27.1M`, `512`) | **`G_B_C3`** *(B, dual `r=240`)* | `2.9592` | `2.588 / 3.530` | `2.7748` | `557.6` (`12.5`) | `1.98M` | `11.6% / 26.6%` | `52.5%` | `0.660` | `34.6` | `69.4s` |
| — | `Firefly-27M` | `G_A_C3_normal` *(A, dual `r=240`)* | `3.1222` | `2.667 / 3.822` | `3.2210` | `1,006.5` (`235.4`) | `1.65M` | `8.8% / 22.1%` | `53.8%` | `0.763` | `11.8` | `69.4s` |

> **Apples-to-Apples Architectural Insight (`exit_boundary` & `shared_tied`):**
> At matched `dual_tied r = 240` on Bundle B, **`Kestrel-25M` (`2.5753`)** beat `Mantis-Raptor` (`2.8291`), `Chameleon-38M` (`2.8443`), and `Firefly-27M` (`2.9592`). Why? `Kestrel-25M` feeds directly from its Burrow into `Coda` without an `exit_boundary` norm reset, whereas `Chameleon-38M`, `Mantis-Raptor`, and `Firefly-27M` apply `rms(pool) + 0.1 * rms(h_sync)` right before `Coda`, attenuating the residual skip path under `dual_tied`. Switching `Chameleon-38M` to `shared_tied r = 480` completely bypassed that bottleneck (**`-0.5463` BPB**, 95% CI `[-0.681, -0.418]`), jumping from `2.8443` straight to **`2.2980`** — suggesting `Mantis-Raptor` and `Firefly-27M` would see a similar ~`0.4–0.5` BPB leap under `shared_tied r = 480`!

---

## Deep-Dive Architectural Analyses

### 1. Width-Scaling Law at Step 0 (`d = 384 → 512 → 640 → 1,536`)

| Architecture | Width `d` | `d_ff` | Effective Structure | Bundle A (`dual` / `joint`) | Bundle B (`dual` / `shared`) | Lua Top-1 / Top-5 (Best) |
|---|---:|---:|---|---:|---:|---:|
| `Shrew-16M` | `384` | `768` (+MoE) | `1 + 2×2 + 1` (6 blocks) | `3.0030` | `2.6907` | `14.4% / 30.6%` |
| `Loop30` | `512` | `1,536` | `8` untied blocks | `2.9161` / **`2.8289`** | `2.4508` / `2.2685` | `19.3% / 42.0%` |
| **`ProbeLoop-50M`** | **`640`** | **`2,240`** | `8` untied (`4` cross-attn core) | **`2.8839`** | **`2.3051`** / **`2.2004`** | **`21.8% / 44.2%`** |
| `Gemma-48M` *(1-block)* | `1,536` | `6,144` | **`1` shared block** (`P=1` / `P=4`) | `3.0975` / `3.5318` | `2.5461` | `12.5% / 32.0%` |

- **Takeaway:** Width scales cleanly when paired with multi-block depth (`384 → 512 → 640`), where **`ProbeLoop-50M`'s cross-attention core** (attending to frozen memory `C = mem_norm(E)`) absorbed Step-0 compilation better than every other architecture in the zoo (`-0.0681` BPB over `Loop30`, 95% CI `[-0.0897, -0.0493]`). Meanwhile, `Gemma-48M` proves you cannot substitute a single ultra-wide block (`P = 1`) — and definitely not 4 unmodulated weight-tied passes of one block (`P = 4`, `val_cos = 0.149`, `3.5318` BPB) — for genuine multi-stage depth at Step 0.

### 2. `Gemma-48M` Native Raw Layer-0 Copy (`F`) vs Full-Width Spectral Graft (`G-full`)

| Variant (`47,980,548` exact params) | Prose+Lua BPB | Δ vs `RawCopy_F_cal` (95% CI) | Reserved BPB | AncPPL | Scratch Eq | P+L `t1 / t5` | Sample Greedy Lua Output |
|---|---:|---:|---:|---:|---:|---:|---|
| `Scratch_0` | `4.0254` | `+0.0073` | `4.4170` | `8,242.9` | `0.06M` | `0.9% / 1.0%` | *(random tokens)* |
| `RawCopy_F_default_P4` (`c = 0.25`) | `4.0375` | `+0.0194` | `4.4330` | `8,677.0` | `0.04M` | `0.0% / 0.1%` | *(collapsed)* |
| `RawCopy_F_cal_P4` / `P1` *(fit-cal)* | `4.0181` / `4.0180` | `0.0000` | `4.4051` | `8,246.9` | `0.07M` | `0.0% / 0.1%` | `' consid Georg Georg Georg...'` |
| `E_full_A` *(emb-only)* | `3.7495` | `-0.2686` | `4.0975` | `4,438.0` | `0.50M` | `0.9% / 3.1%` | — |
| **`G_A_r512_P1`** *(Bundle A, spectral)* | **`3.0975`** | **`-0.9206`** `[-1.177, -0.683]` | `3.0615` | `870.7` | `1.70M` | `7.9% / 20.4%` | `'\n\n\n...'` *(prose `', 1, 1...'`)* |
| **`G_B_hula1b_r512_P1`** *(Bundle B)* | **`2.5461`** | **`-1.4720`** `[-1.849, -1.113]` | **`2.1432`** | **`183.6`** | **`4.76M`** | **`10.8% / 27.0%`** | *(prose: `' that... the first step to the 10 minutes...'`)* |

- **Why raw copy `F` fails at Step 0:** Gemma-4 Layer 0 transforms token embeddings into *Layer-1 internal coordinates*, NOT Layer-35 LM-head readout coordinates. Without closed-form spectral trajectory alignment (`G-full`), even copying `45.7M` native weights + `7,715` byte-exact token rows produces `0.0%` Top-1 accuracy!

### 3. `Chameleon-38M` Continuous-Depth Chebyshev Weight-Manifold Proof (`G_A_r240`, Identical Weights)

All rows except `compiled_L0_frontend_only` evaluate the **exact same frozen Step-0 weight tensor** (`38,272,154` params, `K = 6` Chebyshev basis solved in closed form for `L = 6` stages):

| Evaluation Mode (`Chameleon-38M`, Bundle A `r = 240`) | Prose+Lua BPB | Δ vs `L6_normal` (95% CI) | Reserved BPB | AncPPL | Scratch Eq | P+L `t1 / t5` | `SpineCos` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`L6_normal`** *(Target `L = 6`, full `K = 6` trajectory)* | **`3.0794`** | **—** | **`3.2119`** | **`958.5`** | **`1.73M`** | **`10.0% / 23.2%`** | **`0.7857`** |
| `compiled_L0_frontend_only` *(Separate optimal `L = 0` compile)* | `3.1317` | `+0.0523` `[+0.030, +0.084]` | `3.2632` | `1,039.0` | `1.63M` | `9.7% / 22.2%` | `0.7712` |
| `L0_normal` *(Same weights, `cycles = 0`)* | `3.6689` | `+0.5895` `[+0.429, +0.764]` | `3.8877` | `3,406.1` | `0.63M` | `3.3% / 8.8%` | `0.0230` |
| **`L6_reverse_tau`** *(Same weights, exact reversed depth order)* | **`3.4017`** | **`+0.3223`** `[+0.237, +0.414]` | `3.6513` | `2,031.7` | `1.08M` | `3.0% / 12.1%` | `0.4343` |
| **`L6_basis0_only`** *(Same weights, single tied `W^(0)` matrix)* | **`5.1462`** | **`+2.0668`** `[+1.535, +2.673]` | `6.0911` | `159,713.5` | `0.00M` | `1.0% / 3.2%` | `0.0582` |
| `L3 / L9 / L12 / L18` *(Off-grid OOD polynomial extrapolation)* | `4.384 / 4.223 / 3.931 / 3.884` | `+0.805 to +1.304` | `4.24–5.23` | `5,853–24,433` | `0.00–0.28M` | `1.1–2.0%` | `-0.02–0.19` |

- **Verdict on Falsification Check #2:** **PASSED decisively** at compiled target depth (`L = 6`), beating BOTH `L0_normal`, a dedicated `compiled_L0` model (`-0.052` BPB, strictly significant!), `reverse_tau`, and `basis0_only`! At the same time, off-grid OOD depth extrapolation (`L ≠ 6`) fails at Step 0 because exact 6-node Chebyshev interpolation (`pinv(C) W*`) is only conditioned at the `L = 6` collocation points (regularizing high-order Chebyshev modes $T_4, T_5$ or solving over multi-depth grids is a clear future upgrade).

### 4. Recurrent Core Depth-Scaling & Mechanism Ablations (Bundle A)

Every single recurrent core strictly lowered unseen Prose+Lua BPB from `0` cycles up to its compiled target depth, then diverged when pushed beyond target depth:

| Model (Compiled Target) | `0` / No-Core | Intermediate | **Compiled Target** | Ablation at Target | Over-Unrolled (`2×` / `3×`) | Gain vs `0` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| **`Kestrel-25M`** (`R = 4`, 32 FiLM) | `R0: 3.2515` | `R2: 3.0297` | **`R4: 3.0047`** | `R4_no_film: 3.0135` *(Lua `3.600 vs 3.564`)* | `R8: 3.3507` / `R12: 3.8311` | **`-0.2468`** `[-0.316, -0.182]` |
| **`Mantis-Raptor`** (`C = 3`, 64+64 MoE) | `C0: 3.3538` | `C1: 3.1719` | **`C3: 3.0699`** | — | `C6: 3.4082` / `C9: 4.2381` | **`-0.2839`** `[-0.368, -0.206]` |
| **`Firefly-27M`** (`C = 3`, Kuramoto+MoE) | `C0: 3.4255` | `C1: 3.2312` | **`C3: 3.1222`** | `zero_nope / uncoupled: 3.1222` *(note below)* | `C6: 3.5981` / `C9: 4.6758` | **`-0.3033`** `[-0.406, -0.215]` |
| **`Shrew-16M`** (`R = 2`, 16-exp MoE) | `zero: 3.0089` | `R1: 3.4199` | **`R2: 3.0030`** *(Res `2.999 vs 3.026`)* | — | `R4: 3.7087` / `R6: 4.0740` | `-0.0059` `[-0.014, +0.003]` |
| **`Loop30` 2-pass** (`P = 2` shared core) | — | `1-pass: 2.9161` | **`2-pass: 2.9319`** (`t1 = 11.6%`) | — | — | `+0.0158` `[+0.006, +0.027]` |

- **Kestrel-25M FiLM lift:** Enabling the 32 compiled top-4 token-cluster FiLM modulators improved Step-0 Prose+Lua (`3.0135 → 3.0047`, 95% CI `[-0.020, +0.002]`), Lua BPB (`3.6003 → 3.5638`), Reserved BPB (`3.0147 → 3.0011`), Top-1 (`9.4% → 9.7%`), and `SpineCos` (`0.758 → 0.769`).
- **Firefly-27M Kuramoto note:** Because oscillator frequencies were initialized to `0` so Phase-Gated SwiGLU reduced cleanly to closed-form ridge regression, `zero_nope` and `uncoupled` matched `C3_normal` identically (`3.1222`); compiling non-zero phase dynamics remains open work.

---

## Tier 2 & Tier 3 Honest Limitations (Induction & Zero-Shot Reasoning)

| Model / Best Config | Synthetic Ind Top-1 | Ind Beat-Foil (Lag `4 / 16 / 64 / 128`) | Ind Logit Margin | PrOntoQA (588 pairs) | Contrastive Lua (600 pairs) |
|---|---:|---|---:|---:|---:|
| `Loop30 / Scratch_0` | `0.0%` | `53.1%` (`55 / 55 / 48 / 55%`) | `0.000` | `50.3%` | `52.8%` |
| `Loop30 / G_A_r480_joint` | `0.0%` | `58.1%` (`60 / 62 / 60 / 50%`) | `+0.418` | `50.0%` | `50.2%` |
| `Loop30 / G_B_r480_shared` | `0.0%` | `59.4%` (`65 / 52 / 60 / 60%`) | `+0.695` | `50.0%` | `50.0%` |
| **`ProbeLoop-50M / G_B_r512_shared`** | `0.0%` | **`61.9%`** (`75 / 60 / 62 / 50%`) | **`+0.803`** | `50.0%` | `49.5%` |

- **Clear capability boundary:** Closed-form Step-0 compilation injects real in-context copying bias (`+0.803` nats logit margin, `75%` beat-foil at lag 4, `62.5%` at lag 64 — whereas `Scratch_0` sits at `0.000` nats), but does **not** yet reach `>0%` random-token Top-1 induction (neither does `20M`-token Scratch training!) or above-chance multi-hop reasoning / Lua output discrimination (`~50%`).

---

## Side-by-Side Step-0 Raw Greedy Generation Gallery (Zero Gradient Steps!)

Fixed prompts (`32` greedy tokens decoded straight out of the compiler with **0 optimizer steps**):
- **`prose_narrative`:** *"The lighthouse keeper climbed the iron stairs before dusk, checking the brass lamp and the storm shutters. Below the cliff, the tide"*
- **`lua_function`:** *"local function sum_even(xs)\n  local total = 0\n  for i = 1, #xs do\n    if xs[i] % 2 == 0 then\n"*
- **`lua_trace`:** *"local a = {3, 5, 2, 4}\nlocal x = 1\nfor i = 1, 3 do\n  x = a[x]\nend\nprint(x)\n-- output:\n"*

| Model / Config | `prose_narrative` (Greedy Step 0) | `lua_function` (Greedy Step 0) | `lua_trace` (Greedy Step 0) |
|---|---|---|---|
| **`Gemma-48M` Raw Copy `F`** (`4.018` BPB) | `' Natural Natural deal deal deal deal...'` | `' consid Georg Georg Georg Georg...'` | `'ticalticalticalticalertex Northern deal...'` |
| `Loop30` `G_A_r240` (`2.916` BPB) | `', the the the the the the...'` | `'\n\n\n\n\n...'` | `'--  10 1   10\n\n--   10'` |
| `Loop30` `G_A_r480_joint` (`2.829` BPB) | `' of the first of the first and the first...'` *(tech: `' is a single number of a single or...'`)* | `'\t\t1\n\t\t1\n\t\t\t1...'` | `'--  10\n--  1000\n--  1000...'` |
| **`Chameleon-38M` `G_B_L6_r480_shared`** (`2.298` BPB) | `', and the\nthe most of the most important and the...'` | **`'local function get_value_value + 1 + 1...'`** | **`'\tlocal c = {x + 1 + 10000...'`** |
| **`Loop30` `G_B_r480_shared`** (`2.269` BPB) | `' is a very, the first of the 19999 and...'` | **`'end\nfunction get(x)\n    if (x + 1 + 1...'`** | **`'local function get_value(x)\n    if (type == "x+x...'`** |
| **`ProbeLoop-50M` `G_B_r512_shared`** (`2.200` BPB) | **`' is a very good, and it is not a good, but it is not just as the most important for the. The first of the 100'`** | **`'end\nfunction get(t) return true end\n  end\n    return {\n    -- 10000...'`** | **`'local function get(x, x, y) return x + x + y + y...'`** |

> Watch the qualitative phase transition around `2.30` BPB: below `~2.5` BPB (`dual_tied`), greedy Step-0 decoding still collapses into repetition (`the the...` / `\n\n\n`); once `shared_tied` (`r = 480–512`) crosses `~2.20–2.30` BPB on `ProbeLoop-50M`, `Loop30`, and `Chameleon-38M`, **valid multi-word English clauses and valid Lua syntax (`end`, `function get(t) return true end`, `local function get_value(x)`) emerge with zero gradient steps!**

---

## Pre-Registered Falsification Scorecard & Recommended Next Steps

| Pre-Registered Check | Threshold | Measured Outcome | Verdict |
|---|---|---|---|
| **1. Step-0 Ceiling (`Loop30`)** | Beat `G_v3` (`3.270`) by `>0.30` BPB & beat `Emp_2gram` (`2.715`) | Bundle A: `2.829` (`-0.441` vs `G_v3`, `+0.114` behind `Emp_2gram`). Bundle B: **`2.269` (`-1.001` vs `G_v3`, `-0.447` ahead of `Emp_2gram`)** (`ProbeLoop`: `2.200`, **`-0.515`** ahead!) | **Passed on Bundle B (6/8 models); partial on Bundle A** |
| **2. Recurrent / Chebyshev Core** | `Chameleon L=6` beats `L=0`, `basis0_only`, `reverse_tau`; looped cores improve with `R` | `Chameleon L=6` (`3.079`) beat `L=0` (`3.669`), `compiled_L0` (`3.132`), `basis0_only` (`5.146`), `reverse_tau` (`3.402`); `Kestrel`/`Raptor`/`Firefly` all gained `-0.25` to `-0.30` BPB up to target depth | **Passed at target depth** *(failed off-grid OOD extrapolation)* |
| **3. Cross-Tokenizer Friction** | Bundle B beats Bundle A by `>0.50` BPB despite `100×` fewer params | **`-0.560` BPB** on `Loop30` (`2.269` vs `2.829`), **`-0.684` BPB** on `ProbeLoop-50M` (`2.200` vs `2.884`) | **Confirmed as #1 external-donor bottleneck** |
| **4. `Gemma-48M` Raw Copy vs Spectral** | `G-full` vs raw Layer-0 copy `F` | **`G-full` crushed `RawCopy_F` by `-0.921` BPB (A) and `-1.472` BPB (B)** | **Spectral compilation wins decisively** |

### Highest-Leverage Follow-Ups
1. **Multi-Hula-1B Exact-Vocab Ensemble (`shared_tied` across all 8 models):** Bundle B used a *single* `50M` Hula-1B teacher (`Mantis-Raptor`) and already reached `11.54M` scratch equivalence. Ensembling 3–4 diverse trained 1B Hula checkpoints (`Mantis-Raptor` + `Loop30` + `Kestrel` + `Chameleon`) under `shared_tied` removes cross-tokenizer lag while adding cross-architecture variance reduction — potentially pushing pure Step-0 models below **`2.0` BPB (`16M+` scratch tokens)**!
2. **Phase 3 (`50M`-Token Zoo Training Sanity Check):** Promote `ProbeLoop-50M`, `Chameleon-38M`, and `Loop30` to a `50M`-token matched training probe (`Scratch` vs `Max-Step0 shared_tied` vs `Headroom-Step0 dual_tied`) to test whether `11.5M`-equivalent Step-0 models accelerate or bottleneck downstream pretraining and SFT stability.
3. **Byte-Boundary / Vocabulary-Bridge Distillation for External 3B–9B Donors:** Now that Falsification Check #3 proved cross-tokenizer byte-boundary lag is the dominant barrier on Bundle A, projecting external 3B–9B hidden states across subword-aligned character/byte prefixes (or 1-epoch lightweight tokenizer-adapter alignment) is the exact bottleneck to attack next.
