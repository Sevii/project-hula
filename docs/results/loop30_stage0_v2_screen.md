# Loop30 Stage-1 Stage-0 Spectral Graft v2 Screen (100M)

**Fixing v1's 200× readout bottleneck and `B0 = 22.6` ballast damping turned tied Stage-0 into a clean, unambiguous win over every baseline at 100M positions—including matched Scratch NorMuon (`+4.02%` Prose+Lua BPB, `+4.17%` `wloss_no_pqa`, `+7.79%` reserved BPB), 384-dim 100%-mapped Emb-Only NorMuon (`+1.92%` Prose+Lua, `+1.70%` `wloss_no_pqa`, `+5.70%` reserved BPB), and its exact matched shuffled control (`+4.78%` Prose+Lua, `+4.47%` `wloss_no_pqa`, `+6.69%` reserved BPB). Every promotion check passed (`recipient_eval.advance = True`, `flags = []`).**

Dual-Organ Knockout confirmed true 50/50 dual-organ co-adaptation in `G_v2_wide_rsmuon` (`del_spine = 8.45×`, `del_free = 7.49×`, `dial_resid = 52.0%`, `eff_rank = 149.1 > scratch 142.6`, `SpineCos = +0.476` rising through cooldown, `0.00000` rail drift), while cutting the shuffled structural drag nearly 10× (`-7.75% → -0.80%` Prose+Lua; `-7.14% → -0.31%` `wloss_no_pqa`).

[Audited measurements and hashes](../audits/loop30_stage0_screen_v2.json) · [v1 Baseline Screen](loop30_stage0_screen.md) · [Compiler](../../shared/spectral_graft/stage0_loop30.py) · [Rail-Safe NorMuon](../../shared/spectral_graft/rail_safe_muon.py) · [Completed Modal run](https://modal.com/apps/nicksledgian/main/ap-fKC4nlD1FffzzfGa5kHCUT)

## What Changed from v1 → v2

Reusing the exact cached 3 cross-lab donor bundles (`SmolLM3-3B-Base`, `Gemma-4-E2B`, `Qwen3.5-4B` in `hula-stage0-donor-bundles/hula_anchors_v1_g8_r384_t192`, zero donor recapture cost), v2 made four targeted changes in [stage0_loop30.py](../../shared/spectral_graft/stage0_loop30.py):

1. **Equalized `final_norm` (`1.00 / 1.00` vs v1's `2.01 / 0.05`):** Pre-estimated Layer-7 RMS before compiling Layers 0..7 so `out_emb_std` and `bias_emb_std` yield `final_norm[readout] ≈ 1.0`, matching `final_norm[free] = 1.0` and raising `dial_emb_std` from `0.02 → 0.05` (eliminating v1's 200× readout bottleneck).
2. **Low-ballast rail (`b0 = 5.0`, `univ_scale = 1 → 4`, `c_bias_target = 0.25 * b0`):** Cut Layer-0 ballast RMSNorm energy dramatically so free-complement activations are no longer suppressed across Layers 0..7.
3. **Live free-complement body initialization (`free_out_std = 0.005`):** Fit spine `wo` strictly on spine value channels and initialized `wo[free, free_v]` and `w_down[free, cur_end:]` with Loop30's depth-scaled residual std (`0.02 / sqrt(16) = 0.005`), waking up all ~1,000 unused SwiGLU neurons and free attention paths on Step 1.
4. **Wide orthogonal consensus free embeddings (`stage0_v2_wide`):** Populated `tok_emb[:, 192:480)` with row-normalized orthogonal `[96:384)` 3-donor consensus embedding dimensions (`dial_emb_std = 0.05`, zero self-norm logit bias), matched in `Gs_v2_wide_rsmuon` by applying the exact same length-matched vocab permutation `v_perm`.

## 100M-Position Results (Exact `100,007,936` Positions, Seed `1729`, Pinned `kestrel_v3`)

Compute: `1688.2s` (`28m08s` = **`0.469` H100-hours**, ~$1.85 on Modal, batch `c1a7730b4060485fa3248b3ab53a8cf0`).

| Arm | Prose+Lua BPB | Prose BPB | Lua BPB | `wloss_no_pqa` | Legacy BPB | Reserved BPB | Lua Pairs | PrOntoQA Acc (`both`) | `SpineCos` | `dial_resid` | `eff_rank` | KO (`spine` / `free`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_rsmuon` (Scratch NorMuon) | 1.24548 | 1.36054 | 1.06875 | 2.47723 | 1.14496 | 1.18937 | 3/600 | 50.1% (57) | -0.000 | 61.7% | 142.6 | 2.11× / 14.06× |
| `E384_rsmuon` (Emb-Only 384d) | 1.21883 | 1.33322 | 1.04313 | 2.41485 | 1.12171 | 1.16301 | **5/600** | 49.9% (5) | -0.010 | 48.0% | **154.4** | 11.56× / 5.64× |
| `G_v2_rsmuon` (Stage-0 v2) | 1.20416 | 1.32520 | 1.01827 | 2.39344 | 1.08238 | 1.12126 | **5/600** | 49.5% (40) | **+0.478** | 37.0% | 117.2 | 21.46× / 5.15× |
| **`G_v2_wide_rsmuon`** (v2 + 384d) | **1.19545** | **1.31238** | **1.01586** | **2.37381** | **1.05774** | **1.09670** | 2/600 | 49.7% (33) | **+0.476** | **52.0%** | **149.1** | **8.45× / 7.49×** |
| `Gs_v2_wide_rsmuon` (Shuffled v2) | 1.25546 | 1.36897 | 1.08113 | 2.48486 | 1.13381 | 1.17530 | 2/600 | 47.8% (46) | +0.031 | 75.8% | 115.2 | 1.69× / 57.82× |

### Key Paired Contrasts (`recipient_eval.py`)

| Contrast | Prose+Lua Gain (95% CI) | `wloss_no_pqa` | Reserved BPB | PrOntoQA BPB | Lua Delta (95% CI pp) | `advance` |
|---|---:|---:|---:|---:|---:|---|
| **`G_v2_wide` vs `S_rsmuon`** | **+4.02%** `[+3.30, +4.79]` | **+4.17%** | **+7.79%** | +22.74% | -1 (`[-0.50, 0.00]`) | **True** |
| **`G_v2_wide` vs `E384_rsmuon`** | **+1.92%** `[+1.34, +2.55]` | **+1.70%** | **+5.70%** | +21.50% | -3 (`[-1.17, 0.00]`) | **True** |
| **`G_v2_wide` vs `Gs_v2_wide`** | **+4.78%** `[+3.87, +5.79]` | **+4.47%** | **+6.69%** | +15.63% | 0 (`[-0.50, +0.50]`) | **True** |
| **`G_v2_wide` vs `G_v2`** | **+0.72%** `[+0.28, +1.19]` | **+0.82%** | **+2.19%** | +9.65% | -3 (`[-1.17, 0.00]`) | **True** |
| **`G_v2` vs `S_rsmuon`** | **+3.32%** `[+2.70, +3.96]` | **+3.38%** | **+5.73%** | +14.49% | +2 (`[0.00, +0.83]`) | **True** |
| **`G_v2` vs `E384_rsmuon`** | **+1.20%** `[+0.80, +1.64]` | **+0.89%** | **+3.59%** | +13.12% | 0 (`[-0.67, +0.67]`) | **True** |
| **`E384_rsmuon` vs `S_rsmuon`** | **+2.14%** `[+1.52, +2.74]` | **+2.52%** | **+2.22%** | +1.57% | +2 (`[0.00, +0.83]`) | **True** |
| `Gs_v2_wide` vs `S_rsmuon` | -0.80% `[-1.33, -0.33]` | -0.31% | +1.18% | +8.43% | -1 (`[-0.50, 0.00]`) | False |

### Prose+Lua Trajectory & Iso-Loss Speedups

| Tokens | `S_rsmuon` | `E384_rsmuon` | `G_v2_rsmuon` | `G_v2_wide_rsmuon` | `Gs_v2_wide` | `G_v2_wide` vs `S` | `G_v2_wide` vs `E384` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0M | 4.06137 | 4.23250 | 3.33435 | **3.29537** | 3.98714 | +18.86% | +22.14% |
| 3.0M | 2.71609 | 2.59049 | 2.49081 | **2.44163** | 2.83321 | +10.10% | +5.75% |
| 10.0M | 2.26186 | 2.13481 | 1.98183 | **1.91636** | 2.24493 | +15.28% | +10.23% |
| 20.0M | 1.79500 | 1.59041 | 1.50687 | **1.46776** | 1.64957 | +18.23% | +7.71% |
| 50.0M | 1.38009 | 1.33124 | 1.30751 | **1.29315** | 1.37571 | +6.30% | +2.86% |
| 80.0M | 1.29649 | 1.26347 | 1.25314 | **1.24313** | 1.30680 | +4.12% | +1.61% |
| 90.0M | 1.26401 | 1.23400 | 1.22214 | **1.21226** | 1.27280 | +4.09% | +1.76% |
| 100.0M | 1.24548 | 1.21883 | 1.20416 | **1.19545** | 1.25546 | **+4.02%** | **+1.92%** |

Iso-loss crossings:
- **vs Matched Scratch NorMuon (`S_rsmuon` 100M):**
  - `E384_rsmuon`: `86.1M` Prose+Lua (`1.16×`) / `84.8M` overall BPB (`1.18×`).
  - `G_v2_rsmuon`: `82.5M` Prose+Lua (`1.21×`) / `66.0M` overall BPB (`1.52×`).
  - **`G_v2_wide_rsmuon`: `78.9M` Prose+Lua (`1.27×`) / `45.6M` overall BPB (`2.19×`).**
- **vs Standard Scratch AdamW (`S_adamw` 100M from v1):**
  - `S_rsmuon`: `61.2M` Prose+Lua (`1.63×`) / `61.8M` overall BPB (`1.62×`).
  - `E384_rsmuon`: `47.7M` Prose+Lua (`2.10×`) / `52.3M` overall BPB (`1.91×`).
  - `G_v2_rsmuon`: `43.2M` Prose+Lua (`2.32×`) / `39.6M` overall BPB (`2.53×`).
  - **`G_v2_wide_rsmuon`: `39.9M` Prose+Lua (`2.51×`) / `31.7M` overall BPB (`3.16×`).**

## v1 → v2 Diagnosis Summary & Caveats

- **v1 bottleneck fully resolved:** In v1, `G_rsmuon` had `KO = 347.7× / 1.02×` and `Gs_rsmuon` trailed `S_rsmuon` by `-7.75%`. In v2, `G_v2_wide_rsmuon` achieved balanced dual-organ knockout (`KO = 8.45× / 7.49×`), `eff_rank = 149.1` (above scratch `142.6`), rising `SpineCos` (`+0.435` at 20M → `+0.476` at 100M), and `-0.80%` shuffled drag (`-0.31%` `wloss_no_pqa`), unlocking the full **`+4.02%` Prose+Lua** (`+4.17%` `wloss_no_pqa`) gain over matched Scratch NorMuon.
- **No late-run convergence collapse:** The Prose+Lua gap of `G_v2_wide_rsmuon` vs `S_rsmuon` stabilized cleanly at `+4.12% → +4.09% → +4.02%` over `80M → 90M → 100M`, while the gap vs `E384_rsmuon` **widened** through cooldown (`+1.61% → +1.76% → +1.92%`).
- **Caveats at 100M:** 600-pair exact-match Lua execution remains sparse on a 29M model at 100M tokens (`2–5/600`, all pairwise 95% CIs include `0.0pp`), and balanced 588-pair PrOntoQA reasoning accuracy stays near 50% chance (`47.8–50.1%`). Confirming persistence of the `+4.0%` Prose+Lua advantage and Lua execution lift at a longer horizon (300M–1B tokens, plus Loop30 Stage-2 recurrence) is the clear next step.
