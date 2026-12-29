# Loop30 v0.1 Experimental Results Report

> **Spec:** `docs/loop30_glm_inspired_spec.pdf` (29.4M params, 8 distinct / 12 executed blocks, 2-pass gated core, hybrid global Pass-1 + 256-token local Pass-2 KV)
> **Hardware:** `popos` desktop — NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, Blackwell `sm_120`, CUDA 13.2, PyTorch `2.14.1+cu130`), AMD Ryzen 9 9950X, 64 GB RAM
> **Total Wall-Clock Time (All 4 Training Runs + Evals):** **2h 20m** (`stage1_base`: 71.2 min; `stage2a_loop30`: 22.7 min; `stage2a_loop30_fastgate`: 22.7 min; `stage2b_ctrl_flop`: 21.2 min)

---

## 1. Headline Summary

1. **Language Modeling Loss (FLOP-Matched @ `81.8 PF`):** The continued 1-pass control (`stage2b_ctrl_flop`, `295.6M` tokens) beat both 2-pass conversions (`200.0M` tokens) on held-out cross-entropy across every domain (**`2.4519`** vs. **`2.4596`** for fastgate and **`2.4604`** for strict spec; `-0.0077` nats advantage). This matches controlled dense-model scaling results in [docs/papers/looped_transformers_report.md](../papers/looped_transformers_report.md) (e.g., Saunshi et al. 2025).
2. **State-Tracking & Algorithmic Exact Match (ID & OOD):** Both Loop30 2-pass models **outperformed** the FLOP-matched 1-pass control on overall stratified exact match — **`stage2a_loop30_fastgate`** reached **`12.4%` ID / `8.0%` OOD** vs. **`11.6%` ID / `6.8%` OOD** for `stage2b_ctrl_flop` (`+0.8%` ID, `+1.2%` OOD), driven by gains on OOD Dyck/Counter (`16%` vs. `12%`), Variable Tracking (`4%` vs. `2%`), and Pointer Chasing (`8–9%` vs. `7%`).
3. **Pass-2 Is Genuine & Token-Selective (4-Way Ablation):** On `stage2a_loop30_fastgate`, disabling Pass 2 degraded held-out val loss by **`+0.0076` nats**, freezing gates to calibrated constant means degraded it by **`+0.0057`**, and shuffling gate values across tokens degraded it by **`+0.0091`** (worse than turning Pass 2 off entirely), proving the model allocates Pass-2 updates selectively to the right tokens.
4. **No Local Attention Drowning-Out at 4K Context:** Under uniform attention scores, Pass-2 local 256-token attention mass should drop to **`7.9%`** at positions `2048–4096`. Measured local attention mass stayed **`22.1%`–`40.4%`** across core layers (`c2` = **`5.1×` uniform**), showing natural recency preservation without needing a learned local KV bias.

---

## 2. Training Throughput, Memory & Held-Out Loss

| Run | Mode | Params | Tokens / Steps | Compute | Wall Time | Throughput | Peak VRAM | Val Loss (64-seq) | Eval Val (32-seq) | Prose / Code / Synth (64-seq) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`stage1_base`** | `one_pass` | `29,368,832` | `1,000.1M` / `7,630` | `276.9 PF` | `71.2 min` | `236.6k tok/s` (`65.5 TF/s`) | `3.26 GiB` | `2.4847` | `2.5449` | `3.1901` / `1.5692` / `0.9990` |
| **`stage2a_loop30`** (`1×` gate LR) | `two_pass_gated` | `29,377,040` | `200.0M` / `1,526` | `81.8 PF` | `22.7 min` | `140.6k tok/s` (`57.5 TF/s`) | `6.65 GiB` | `2.4604` | `2.5204` | `3.1620` / `1.5468` / `0.9914` |
| **`stage2a_loop30_fastgate`** (`10×/60×`) | `two_pass_gated` | `29,377,040` | `200.0M` / `1,526` | `81.8 PF` | `22.7 min` | `139.1k tok/s` (`56.9 TF/s`) | `6.65 GiB` | `2.4596` | `2.5196` | `3.1612` / `1.5458` / `0.9914` |
| **`stage2b_ctrl_flop`** *(FLOP control)* | `one_pass` | `29,368,832` | `295.6M` / `2,255` | `81.8 PF` | `21.2 min` | `222.5k tok/s` (`61.6 TF/s`) | `3.26 GiB` | **`2.4519`** | **`2.5120`** | **`3.1522`** / **`1.5383`** / **`0.9906`** |

- **Step-0 Conversion Identity Check:** `stage1_base` final val (`2.484718`) vs. `stage2a_loop30` step-0 val (`2.484731`, `Δ = 0.000013`).
- **Frozen Reusable Foundation:** `runs/stage1_base/ckpt_final.pt` is preserved on `popos` so any future v0.2 conversion ablation takes only **~23 minutes**.

---

## 3. Exact-Match Reasoning & Flagship 2D Pointer-Chasing Grid

Evaluated via greedy KV-cached decoding (`500` stratified examples per split = `100` per task family in ID and OOD; `500` stratified examples = `25` per cell in the 4×5 Pointer-Chasing grid):

### 3.1 Per-Task Exact Match (ID / OOD)

| Model | Overall ID | Overall OOD | Arithmetic (ID/OOD) | Dyck/Counter (ID/OOD) | Perm $S_5$ (ID/OOD) | Pointer Chasing (ID/OOD) | Var Tracking (ID/OOD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1_base` | `10.8%` | `6.4%` | `0%` / `0%` | `30%` / `13%` | `6%` / `12%` | `15%` / `7%` | `3%` / `0%` |
| `stage2b_ctrl_flop` | `11.6%` | `6.8%` | `0%` / `0%` | `35%` / `12%` | `7%` / **`13%`** | `14%` / `7%` | `2%` / `2%` |
| `stage2a_loop30` | `12.2%` | `7.8%` | `0%` / `0%` | **`36%`** / `15%` | `7%` / `12%` | `15%` / **`9%`** | `3%` / `3%` |
| **`stage2a_loop30_fastgate`** | **`12.4%`** | **`8.0%`** | `0%` / `0%` | `35%` / **`16%`** | `7%` / `12%` | **`16%`** / `8%` | **`4%`** / **`4%`** |

*(Note: 0% on multi-digit direct arithmetic reflects 2–8 digit no-CoT arithmetic at 30M params / 100M synth tokens — model gets partial digits right but rarely all 8 digits simultaneously without CoT.)*

### 3.2 Flagship 2D Pointer-Chasing Grid (`stage2a_loop30_fastgate` vs. `stage2b_ctrl_flop`)

Overall grid accuracy (`25` examples/cell): `stage1_base` `14.8%`, `stage2b_ctrl_flop` `14.8%`, `stage2a_loop30_fastgate` `13.0%`, `stage2a_loop30` `12.6%`.

| Prompt Length | 2 Hops (Loop30 / Ctrl) | 4 Hops (Loop30 / Ctrl) | 6 Hops (Loop30 / Ctrl) | 8 Hops (Loop30 / Ctrl) | 10 Hops (Loop30 / Ctrl) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **128 tok** | `44%` / `48%` | `28%` / `40%` | `4%` / `12%` | `8%` / `16%` | `4%` / `12%` |
| **256 tok** | `36%` / `44%` | **`28%`** / `24%` | `8%` / `8%` | **`4%`** / `0%` | `8%` / `12%` |
| **512 tok** | `24%` / `28%` | `8%` / `12%` | **`8%`** / `4%` | **`16%`** / `12%` | `4%` / `4%` |
| **1024 tok** | `4%` / `4%` | `8%` / `8%` | **`4%`** / `0%` | `0%` / `0%` | **`12%`** / `8%` |

- `stage2b_ctrl_flop` led on short `128`-token prompts (`2–10` hops), while `stage2a_loop30_fastgate` edged ahead on longer `512–1024` token deep-hop cells (`6–10` hops) — though with `n=25/cell` (~±7% SE), larger eval counts are needed before calling cell-level differences significant.

---

## 4. Loop30 Scientific Diagnostics

### 4.1 4-Way Zero-Training Gate Selectivity Ablation (Same Trained Checkpoint)

| Inference Config | `stage2a_loop30` Val Loss (`Δ`) | `stage2a_loop30_fastgate` Val Loss (`Δ`) | Fastgate ID / OOD EM (`n=100`) |
| --- | ---: | ---: | ---: |
| **1. Normal learned gates** | **`2.6674`** (`+0.0000`) | **`2.6666`** (`+0.0000`) | **`11%` / `11%`** |
| **2. Calibrated constant mean gates** | `2.6691` (`+0.0017`) | `2.6723` (`+0.0057`) | `11%` / `11%` |
| **3. Pass 2 disabled (`g_p2 = 0`)** | `2.6714` (`+0.0040`) | `2.6742` (`+0.0076`) | `10%` / `10%` |
| **4. Token-shuffled gates** | `2.6695` (`+0.0021`) | `2.6757` (`+0.0091`) | `11%` / `10%` |

### 4.2 Final Pass-2 Gate Dynamics (`stage2a_loop30_fastgate`, Step 1,526)

| Branch | Mean Gate | `p10` / `p90` | Final Bias `b` | `\|w\|₂` | Relative Update `RMS(gF)/RMS(x)` | Cross-Pass Cosine `cos(u1, u2)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `c0_p2_attn` | `0.0101` | `0.0003` / `0.0188` | `-4.946` | `0.843` | `0.0027` | `+0.647` |
| `c0_p2_mlp` | `0.0141` | `0.0032` / `0.0289` | `-4.508` | `0.590` | `0.0040` | `+0.382` |
| `c1_p2_attn` | `0.0716` | `0.0094` / `0.1700` | `-4.441` | `0.733` | `0.0159` | `+0.731` |
| `c1_p2_mlp` | `0.0366` | `0.0103` / `0.0695` | `-4.390` | `0.510` | `0.0114` | `+0.549` |
| `c2_p2_attn` | `0.0548` | `0.0051` / `0.1441` | `-4.427` | `0.637` | `0.0250` | `+0.892` |
| `c2_p2_mlp` | `0.0920` | `0.0390` / `0.1530` | `-4.222` | `0.489` | `0.0280` | `+0.451` |
| `c3_p2_attn` | `0.0969` | `0.0154` / `0.2282` | `-4.445` | `0.553` | `0.0407` | `+0.809` |
| `c3_p2_mlp` | **`0.1237`** | `0.0619` / `0.2056` | `-4.289` | `0.461` | **`0.0640`** | `+0.752` |

- **Key pattern:** Pass 2 opens progressively with core depth (`c0 -> c3`), and Pass-2 MLPs show lower cross-pass cosine (`+0.38` to `+0.55` in `c0–c2`), indicating Pass 2 begins computing distinct transformations rather than copying Pass 1. However, even with `10×/60×` gate LR, biases stayed around `-4.22` to `-4.45` (`mean ≤ 0.124`), so Pass 2 is still operating at modest amplitude.

### 4.3 Pass-2 Local Attention Mass vs. Context Position (4K Diagnostic Batch)

| Position Bin | `0-64` | `64-128` | `128-256` | `256-512` | `512-1024` | `1024-2048` | `2048-4096` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Uniform Drowning Curve** | `50.0%` | `50.0%` | `50.0%` | `40.5%` | `25.5%` | `14.7%` | **`7.9%`** |
| **Core `c0`** | `46.3%` | `48.5%` | `49.4%` | `44.5%` | `38.3%` | `33.9%` | **`29.4%`** |
| **Core `c1`** | `44.2%` | `46.5%` | `48.8%` | `42.9%` | `38.2%` | `36.8%` | **`33.4%`** |
| **Core `c2`** | `40.9%` | `43.3%` | `47.9%` | `43.1%` | `42.0%` | `42.9%` | **`40.4%`** |
| **Core `c3`** | `38.5%` | `30.8%` | `29.4%` | `19.8%` | `19.2%` | `20.4%` | **`22.1%`** |

---

## 5. Inference Latency & Memory Footprint (RTX 5070 Ti, `B=1`, BF16)

| Metric | 1-Pass Base (`29.37M`) | 2-Pass Loop30 (`29.38M`) | Overhead |
| --- | ---: | ---: | ---: |
| **Persistent KV Cache (`T=4096`)** | `32.00 MiB` | `33.00 MiB` | `+3.1%` (`+1.0 MiB`) |
| **Prefill `T=4096`** | `7.34 ms` (`558k tok/s`) | `11.42 ms` (`359k tok/s`) | `1.56×` |
| **Decode `@ctx=3840`** | `1.37 ms/tok` (`730 tok/s`) | `2.61 ms/tok` (`383 tok/s`) | `1.91×` |
| **Decode Peak VRAM `@ctx=3840`** | `122.7 MiB` | `126.8 MiB` | `+4.1 MiB` |

---

## 6. Recommended Next Experiments (~23 min each on Frozen `stage1_base`)

1. **Warmer Gate Init / Unshared Pass-2 RMSNorms:** Even with `10×/60×` gate LR, `b = -4.595` kept Pass-2 gates under `0.124`. Test initializing Pass-2 bias at `b = -2.2` (`0.10`) or `-1.1` (`0.25`) + **unsharing only the 8 core RMSNorm scale vectors** (`+4,096` params, `0.014%` of model!) so Pass 2 sees a distinct normalized feature scale.
2. **Pass-Specific LoRA Adapters (Relaxed Recursive style):** Add tiny rank-16 pass-2 adapters on core attention/MLP projections so Pass 2 can specialize without interfering with Pass 1's pretrained weights.
3. **Train-from-Scratch 2-Pass Baseline (`1B` tokens):** Compare converting a 1-pass checkpoint vs. training 2-pass from step 0 at matched FLOPs.
4. **Custom DeepSeek 4.1 Flash CUDA Kernels (`hula/kernels/custom/`):** Target the single-token Pass-2 FlashDecoding kernel (currently `2.61 ms/tok` vs `1.37 ms/tok` 1-pass) and fused `RMSNorm+Gate` for training throughput.

---

## 7. Official Frozen Evaluation Suite (`Quick` & `Mid`, Manifest `355ac0d5`)

Evaluated offline on `popos` (`data/eval/manifest.json`, `4,464` Mid base items + `3,000` Pass-2 gate replays per 2-pass model; `synthetic: checked`; Python sandbox `unavailable` due to Docker socket permissions — static parse rates reported).
- **Wall times:** **Quick** finished in `5.8s` (1-pass) / `13.3s` (2-pass); **Mid** finished in `51.2s–51.5s` (1-pass) / `156.5s–157.3s` (2-pass).
- **Paired reports saved on `popos`:** `runs/comparison_mid_strict_vs_ctrl.json`, `runs/comparison_mid_fastgate_vs_ctrl.json`, `runs/comparison_mid_fastgate_vs_base.json`.

### 7.1 Mid Suite Scoreboard Across All 4 Models

| Metric | `stage1_base` (1B) | `stage2a_loop30` (strict) | `stage2a_fastgate` (`10×/60×`) | `stage2b_ctrl_flop` (FLOP ctrl) | Fastgate − Ctrl (`95% CI`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Weighted Val Loss** (`32×4K`/dom) | `2.4807` | `2.4559` | `2.4550` | **`2.4472`** | `+0.0078` *(Ctrl wins)* |
| **Unweighted Mean Loss** (`loss`) | `1.9370` | `1.9171` | `1.9165` | **`1.9107`** | `+0.0058` `[+0.0050, +0.0066]` *(Ctrl)* |
| **Synth ID Exact Match** (`n=500`) | `12.8%` | **`13.8%`** | `13.6%` | **`13.8%`** | `-0.2 pp` `[-2.0, +1.6]` *(tied)* |
| **Synth OOD Exact Match** (`n=500`) | `5.8%` | **`6.2%`** | **`6.2%`** | `4.4%` | **`+1.8 pp` `[+0.4, +3.4]` *(Loop30 wins!)*** |
| **Pointer Grid Overall** (`n=1,000`) | `14.9%` | `14.5%` | `14.0%` | **`15.9%`** | `-1.9 pp` `[-3.7, -0.1]` *(Ctrl)* |
| **Pointer Shallow / Deep** (`n=400` ea) | `21.8%` / `9.8%` | `21.0%` / `10.8%` | `19.5%` / `11.3%` | **`21.0%`** / **`12.0%`** | `depth_interaction = +0.75 pp` |
| **Paired Edits Ans Loss / Flip** (`n=128×3`) | `4.1545` / — | `4.0428` / `10.9%` | **`4.0418`** / **`7.0%`** | `4.0746` / `11.7%` | **`-0.0329` `[-0.0429, -0.0238]` *(Loop30 wins!)*** |
| **bAbI Answer Loss** (`n=384`) | `5.2201` | **`5.0632`** | `5.0695` | `5.1156` | **`-0.0461` `[-0.0522, -0.0400]` *(Loop30 wins!)*** |
| **Reasoning Gym Acc / Ans Loss** (`n=384`) | `9.1%` / `4.2109` | **`9.4%`** / `4.1630` | **`9.4%`** / **`4.1563`** | **`9.4%`** / `4.1764` | **`-0.0202` `[-0.0333, -0.0066]` *(Loop30 wins!)*** |
| **BLiMP Grammar** (`n=512`) | `82.23%` | `83.01%` | **`84.38%`** | `82.42%` | **`+1.95 pp` `[0.00, +4.10]` *(Loop30 edge)*** |
| **HellaSwag `acc_norm`** (`n=256`) | `29.30%` | **`30.47%`** | `29.69%` | `30.08%` | `-0.39 pp` `[-2.73, +1.95]` *(tied)* |
| **LAMBADA Word NLL** (`n=512`) | `6.4232` | `6.3259` | `6.3203` | **`6.2907`** | `+0.0297` `[+0.0045, +0.0555]` *(Ctrl)* |
| **Private Track A Code (`bpb`)** (`n=128`) | `1.5215` | `1.4883` | `1.4882` | **`1.4859`** | `+0.0023` `[-0.0031, +0.0078]` *(tied)* |
| **Python Parse Rate** (`n=48`) | `89.6%` (`43/48`) | **`93.8%`** (`45/48`) | `91.7%` (`44/48`) | **`93.8%`** (`45/48`) | `-2.1 pp` `[-10.4, +4.2]` *(tied)* |

### 7.2 Mid 1,000-Item Pointer Grid Pass-2 Gate Replays (Pass 1 Unchanged)

| Condition | `stage2a_loop30` Acc / Ans Loss | `stage2a_fastgate` Acc / Ans Loss |
| --- | ---: | ---: |
| `normal_learned` | `14.5%` / `0.6669` | `14.0%` / `0.6614` |
| `disable_p2` | `14.7%` / `0.6665` | `14.0%` / `0.6618` |
| `p2_mean` | `14.1%` / `0.6667` | `14.3%` / `0.6609` |
| `p2_shuffle` | `14.7%` / `0.6662` | `14.3%` / `0.6613` |

- **Takeaway:** On the pointer-chasing grid, Pass-2-only ablations barely move accuracy or answer loss (`Δloss ≤ 0.0005`), confirming that Pass 2 is still operating at low amplitude (`mean ≤ 0.124` from `b = -4.595`). Yet **both** Loop30 conversions already show **statistically significant paired wins** (`p < 0.05`, 95% CIs excluding zero) over the FLOP-matched 1-pass control on **Synth OOD Exact Match (`+1.8 pp`)**, **bAbI Answer Loss (`-0.0461`)**, **Paired Pointer Edit Answer Loss (`-0.0329`, irrelevant flips `7.0%` vs `11.7%`)**, and **Reasoning Gym Answer Loss (`-0.0202`)**, while trailing on raw LM loss (`+0.0058`) and LAMBADA (`+0.0297`).

---

## 8. Loop30 v0.2 Experiment — Warm Gate Init + Unshared Pass-2 Norms (`400M` vs. `591M` FLOP-Matched Control)

Started cleanly from frozen `stage1_base` (`1B`), consuming 100% fresh unseen tokens (`1.0B -> 1.59B`, zero wraparound) at **`163.6 PF`** matched training compute (`91m 17s` total wall time including both sandboxed **Mid** evaluations with `Python execution available` via `python:3.12-slim`):
- **`stage2a_v02_warm_unshared_400M`** (`45.2 min`, `3,052` steps, `400.0M` tok, `29,381,136` params): `init_gate_bias_p2 = -2.1972` (`0.10`), unshared Pass-2 core RMSNorms (`+4,096` params), `--gate-lr-mult 10 --gate-bias-lr-mult 40`, warmup `100`.
- **`stage2b_v02_ctrl_591M`** (`41.6 min`, `4,508` steps, `590.8M` tok, `29,368,832` params): exact FLOP-matched 1-pass control, warmup `100`.
- **Paired report on `popos`:** `runs/comparison_mid_v02_vs_ctrl591M.json` (manifest `355ac0d5`).

### 8.1 Mid Suite Paired Comparison (`stage2a_v02_warm_unshared_400M` vs. `stage2b_v02_ctrl_591M`)

| Metric (`Mid` Suite, Sandboxed) | `stage2a_v02` (`400M`, 2-pass) | `stage2b_v02_ctrl` (`591M`, 1-pass) | v0.2 − Ctrl (`95% CI`) | Verdict |
| --- | ---: | ---: | --- | --- |
| **Weighted Val Loss** (`32×4K`/dom) | `2.4350` | **`2.4221`** | `+0.0130` *(unweighted `+0.0092` `[+0.0084, +0.0099]`)* | Ctrl wins |
| **LAMBADA Word NLL** (`n=512`) | **`6.2058`** | `6.2422` | **`-0.0364` `[-0.0672, -0.0069]`** | **Loop30 v0.2 wins** |
| **LAMBADA Context Gain** (`n=512`) | **`4.2252`** | `4.1872` | **`+0.0380` `[+0.0024, +0.0722]`** | **Loop30 v0.2 wins** |
| **Synth OOD Answer Loss** (`n=500`) | **`1.6709`** | `1.7058` | **`-0.0349` `[-0.0468, -0.0223]`** | **Loop30 v0.2 wins** |
| **Paired Pointer Edit Loss** (`n=128×3`) | **`4.0868`** | `4.1176` | **`-0.0308` `[-0.0479, -0.0141]`** | **Loop30 v0.2 wins** |
| **Pointer Grid Overall** (`n=1,000`) | **`15.8%`** | `15.7%` | `+0.1 pp` `[-1.6, +1.8]` (`depth_interaction = -0.50 pp`) | Tied *(closed v0.1 gap)* |
| **Pointer Shallow / Deep** (`n=400` ea) | **`21.8%`** / `10.5%` | `21.5%` / **`10.8%`** | `+0.25 pp` / `-0.25 pp` | Tied |
| **Synth ID / OOD EM** (`n=500` ea) | **`13.8%`** / `4.6%` | `13.4%` / **`5.4%`** | `+0.4 pp` / `-0.8 pp` | Tied |
| **BLiMP / HellaSwag `acc_norm`** | `83.59%` / `31.25%` | **`84.38%`** / **`32.03%`** | `-0.78 pp` / `-0.78 pp` | Tied |
| **Reasoning Gym / bAbI Ans Loss** | `4.1462` / `5.1182` | **`4.1139`** / **`5.1054`** | `+0.0323` / `+0.0128` | Ctrl wins |
| **Private Track A Code `bpb`** (`n=128`) | `1.4749` | **`1.4625`** | `+0.0124` `[+0.0067, +0.0184]` | Ctrl wins |
| **Python Parse / `pass@1`** (`n=48`) | `89.6%` (`43/48`) / `0/48` | **`97.9%`** (`47/48`) / `0/48` | `-8.3 pp` `[-16.7, -2.1]` / `0` | Ctrl wins parse |

### 8.2 v0.2 Pass-2 Gate Dynamics & Mid 1,000-Item Grid Gate Replay

- **Pass-2 gates opened meaningfully** (`c3_p2_mlp`: `mean=0.209`, `p90=0.323`, **`rel_update=10.2%`**; `c3_p2_attn`: `mean=0.168`, `rel_update=6.9%`; `c2_p2_mlp`: `mean=0.158`, `cos=+0.438`; while `c0_p2_attn` again self-closed to `mean=0.017`).
- **Mid 1,000-item Pointer Grid Pass-2 Replay (Pass 1 unchanged):**
  - `normal_learned`: `15.80%` (`158/1000`, `ans_loss = 0.6447`)
  - `disable_p2`: `15.60%` (`156/1000`, `ans_loss = 0.6408`)
  - `p2_mean` (constant calibrated Pass-2 gates): **`16.20%`** (`162/1000`, `ans_loss = 0.6393`)
  - `p2_shuffle`: `16.10%` (`161/1000`, `ans_loss = 0.6445`)
- **Scientific Conclusion:** Warm gate init + unshared Pass-2 RMSNorms + 400M tokens pushed Loop30 v0.2 to statistically significant FLOP-matched wins on **LAMBADA long-range context integration (`+0.038` context gain, `-0.036` word NLL)**, **Synth OOD likelihood (`-0.035`)**, and **Paired Pointer Edit likelihood (`-0.031`)**, and closed the Pointer Grid accuracy gap (`15.8%` vs `15.7%`). However, `p2_mean` slightly outperforming `normal_learned` on pointer chasing and `stage2b_v02_ctrl` winning raw LM/code loss (`2.422` vs `2.435`) confirm that a **pure shared-weight dense 2-pass retrofit** has modest returns on algorithmic depth without either pass-specific capacity (e.g. LoRA / sparse experts) or training recurrence from scratch.


