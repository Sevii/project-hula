# Loop30 Stage-1 Tied Stage-0 Spectral Graft Screen (100M)

**Full tied Stage-0 + Rail-Safe NorMuon (`G_rsmuon`) delivered massive genuine functional transfer (`+7.52%` Prose+Lua BPB over shuffled `Gs_rsmuon`, `+11.64%` over matched scratch `S_rsmuon` at 20M tokens, `2.17×` iso-BPB speedup vs `S_adamw`), with permanent spine retention (`spine_cos = +0.403`). However, by 100M tokens on Prose+Lua it only edged out matched scratch NorMuon (`S_rsmuon`) by `+0.35%` (`1.24542` vs `1.24977`, `advance = False`).**

Dual-Organ Knockout pinpointed the exact reason: our `dual_tied` readout scaling (`final_norm[free] = 0.05`, `tok_emb[:, free] = 0.02` vs `final_norm[readout] > 2.0`, `tok_emb[:, readout] = 0.10`) created a **~220× readout gain bottleneck** that unplugged all 318 free dimensions (`62.1%` of `d_model`) from the output logits (`del_free_ppl_mult = 1.02×` despite `dial_resid_pct = 48.04%`), while the frozen `B0 = 22.63` ballast rail damped free-complement activations. Together those imposed a **`-7.75%` structural handicap** (`Gs_rsmuon` vs `S_rsmuon`) that nearly cancelled Stage-0's `+7.52%` aligned transfer by 100M.

[Audited measurements and hashes](../audits/loop30_stage0_screen_v1.json) · [Compiler](../../shared/spectral_graft/stage0_loop30.py) · [Rail-Safe NorMuon](../../shared/spectral_graft/rail_safe_muon.py) · [Worker](../../scripts/loop30_stage0_worker.py)

## Experimental Setup

- **Recipient:** `Loop30` Stage 1 (`mode="one_pass"`, 8 layers, `d_model=512`, `d_ff=1536`, `V=8192` strictly tied embeddings, exact `29,368,832` params, `intra_doc_mask=True`).
- **Donors (reusable Modal bundle `hula-stage0-donor-bundles/hula_anchors_v1_g8_r384_t192`):**
  - `HuggingFaceTB/SmolLM3-3B-Base` (`7,768` byte-exact + `416` subword-avg + `8` special = `100%` Hula vocab coverage)
  - `google/gemma-4-E2B` (`7,825` + `359` + `8` = `100%`)
  - `Qwen/Qwen3.5-4B` (`7,821` + `363` + `8` = `100%`)
- **Anchor suite & Fit-Wide GPA (`r_fit=384 → rank=96`, `dual_tied`):** 118 original zero-leakage passages interleaved across prose, Lua 5.4, reasoning rules, and code/math (`sha256: d16262b8...`). Held-out shared variance **`73.54%`**, layer `val_cos` `0.794 → 0.743 → 0.774`, held-out Step-0 anchor BPB **`3.0843`** (`PPL 552.56` vs `8,811.46` scratch), unseen 135-doc Hula cohort Step-0 Prose+Lua BPB **`3.25753`** (vs `4.06136` scratch, `4.51561` shuffled).
- **Training & evaluation:** Exact pinned `kestrel_v3` 100M stream (`100,007,936` positions, `1,984` updates, seed `1729`), evaluated with Hula's revised promotion rule (`recipient_eval.py`: pooled **Prose+Lua BPB** and **`wloss_no_pqa`** lead, with 600-pair Lua execution and 588-pair balanced PrOntoQA accuracy reported separately).
- **Compute:** `173.8s` donor capture (`ap-bJJ5q9ZvgX4Xoj8aQi4EQ5`) + `1640.4s` 6-arm 100M screen (`ap-ToVuEbZFoa4aEbQOnIpQeG`, batch `d95d40b4a7e94c2c991ebbb8599dbee2`) = **`0.504` H100-hours total (~$2.00)**.

## 100M-Position Results (All 6 Arms)

Lower BPB and weighted loss are better. `del_spine` zeroes `[0:192)` and `del_free` zeroes `[192:510)` immediately before the tied LM head.

| Arm | Init + Optimizer | Prose+Lua BPB | `wloss_no_pqa` | Legacy BPB | Reserved BPB | Lua Pairs | PrOntoQA Acc (`both`) | `SpineCos` | `dial_resid` | `eff_rank` | KO (`spine` / `free`) | Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_adamw` | Scratch + AdamW | 1.34523 | 2.66408 | 1.21186 | 1.24771 | 1/600 | 51.4% (49) | -0.009 | 62.2% | 128.1 | 2.12× / 15.10× | 233s |
| `E_adamw` | Emb-Only (100% map) + AdamW | 1.30770 | 2.58917 | 1.17841 | 1.21488 | 4/600 | 49.6% (22) | +0.001 | 49.8% | 132.0 | 3.89× / 9.63× | 215s |
| `G_adamw` | Stage-0 + AdamW | 1.45649 | 2.91020 | 1.28307 | 1.33489 | 0/600 | 49.7% (36) | +0.471 | 34.9% | 50.0 | 191.1× / 1.01× | 212s |
| `S_rsmuon` | Scratch + NorMuon | 1.24977 | 2.47950 | 1.13137 | 1.17036 | 5/600 | 50.6% (67) | -0.003 | 61.8% | 141.5 | 2.18× / 13.59× | 259s |
| `G_rsmuon` | Stage-0 + Rail-Safe NorMuon | **1.24542** | **2.46932** | **1.09783** | **1.13796** | **5/600** | 50.3% (24) | **+0.403** | 48.0% | 120.8 | **347.7× / 1.02×** | 268s |
| `Gs_rsmuon` | Shuffled Stage-0 + Rail-Safe NorMuon | 1.34669 | 2.65647 | 1.21450 | 1.25720 | 1/600 | 49.7% (2) | -0.004 | 39.0% | 85.1 | 249.3× / 1.13× | 270s |

### Key Paired Contrasts (`recipient_eval.py`)

| Contrast | Prose+Lua Gain (95% CI) | `wloss_no_pqa` | Reserved BPB | PrOntoQA BPB | Lua Delta | `advance` |
|---|---:|---:|---:|---:|---:|---|
| `E_adamw` vs `S_adamw` | **+2.79%** `[+2.07, +3.67]` | +2.81% | +2.63% | +2.62% | +3 (`4 vs 1`) | **True** |
| `G_rsmuon` vs `S_adamw` | **+7.42%** `[+6.16, +9.00]` | +7.31% | +8.80% | +18.74% | +4 (`5 vs 1`) | **True** |
| `G_rsmuon` vs `Gs_rsmuon` | **+7.52%** `[+6.44, +8.61]` | +7.04% | +9.48% | +19.32% | +4 (`5 vs 1`) | **True** |
| `G_rsmuon` vs `G_adamw` | **+14.49%** `[+13.15, +16.02]` | +15.15% | +14.75% | +14.14% | +5 (`5 vs 0`) | **True** |
| `G_rsmuon` vs `S_rsmuon` | +0.35% `[-0.35, +1.09]` | +0.41% | +2.77% | +14.89% | 0 (`5 vs 5`) | **False** (`prose_code_bpb`) |
| `Gs_rsmuon` vs `S_rsmuon` | **-7.75%** `[-8.77, -6.82]` | -7.14% | -7.42% | -5.49% | -4 (`1 vs 5`) | **False** |
| `G_adamw` vs `S_adamw` | **-8.27%** `[-9.32, -7.22]` | -9.24% | -6.99% | +5.35% | -1 (`0 vs 1`) | **False** |

### Prose+Lua Trajectory (0M → 100M)

| Tokens | `S_adamw` | `E_adamw` | `S_rsmuon` | `G_rsmuon` | `Gs_rsmuon` | `G` vs `S` (rsm) | `G` vs `Gs` (rsm) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0M | 4.06137 | 4.11788 | 4.06137 | **3.25753** | 4.51560 | **+19.79%** | +27.86% |
| 3.0M | 2.83809 | 2.72556 | 2.71537 | **2.65194** | 3.12859 | +2.34% | +15.24% |
| 10.0M | 2.29922 | 2.28555 | 2.25670 | **2.11879** | 2.61776 | +6.11% | +19.06% |
| 20.0M | 2.05192 | 2.02509 | 1.78495 | **1.57719** | 2.28916 | **+11.64%** | **+31.10%** |
| 30.0M | 1.92410 | 1.81886 | 1.53686 | **1.47430** | 1.82416 | +4.07% | +19.18% |
| 50.0M | 1.62429 | 1.48168 | 1.37470 | **1.35760** | 1.52488 | +1.24% | +10.97% |
| 80.0M | 1.40565 | 1.35932 | 1.29585 | 1.29585 | 1.40514 | +0.00% | +7.78% |
| 100.0M | 1.34523 | 1.30770 | 1.24977 | **1.24542** | 1.34669 | +0.35% | +7.52% |

Iso-loss crossings against final `S_adamw` (100M):
- `E_adamw`: `83.8M` Prose+Lua (`1.19×`) / `80.5M` overall BPB (`1.24×`).
- `S_rsmuon`: `59.5M` Prose+Lua (`1.68×`) / `56.5M` overall BPB (`1.77×`).
- `G_rsmuon`: **`55.3M` Prose+Lua (`1.81×`)** / **`46.0M` overall BPB (`2.17×`)**.

## Four Scientific Takeaways

1. **100%-mapped multi-donor Emb-Only (`E_adamw`) is a clean, zero-overhead win.** With zero structural scaffolding, `E_adamw` gained `+2.79%` Prose+Lua (`+2.81%` `wloss_no_pqa`, `4 vs 1` Lua) and passed `recipient_eval` cleanly (`advance = True`).
2. **True functional Stage-0 transfer is large and unambiguous.** `G_rsmuon` beat its matched shuffled control `Gs_rsmuon` by **`+7.52%` Prose+Lua**, **`+7.04%` `wloss_no_pqa`**, **`+9.48%` reserved BPB**, and `5 vs 1` Lua pairs (`advance = True`), while crushing `S_rsmuon` by **`+11.64%` at 20M tokens** (`1.466` vs `1.812` BPB on Lua!). `SpineCos` stayed locked at **`+0.403`** across all 100M tokens (`0.00000` rail drift).
3. **Optimizer separation was decisive.** `S_rsmuon` proved NorMuon alone gave `1.68×` over `S_adamw`, while plain AdamW broke Stage-0 (`G_adamw = 1.45649`, `-8.27%` worse than `S_adamw`) because unscaled ballast-rail column gradients dominated grad clipping and crushed rank (`eff_rank = 50.0`). `RailSafeNorMuonAdamW` rescued Stage-0 by `+14.49%` Prose+Lua.
4. **Why `G_rsmuon` plateaued against `S_rsmuon` after 50M (the exact bottleneck to fix in v2):**
   - **220× free-complement readout bottleneck:** In `dual_tied`, we initialized `final_norm[free] = 0.05` and `tok_emb[:, free] ~ N(0, 0.02)` versus `final_norm[readout] > 2.0` and `tok_emb[:, readout] ~ 0.10`. Even though the 8 transformer blocks grew strong free-complement representations (`dial_resid_pct = 48.04%`), Dual-Organ Knockout proved the output head barely read them (`del_free_ppl_mult = 1.02×` vs `13.59×` in `S_rsmuon`)! `G_rsmuon` was forced to predict next tokens through a **96-dim readout bottleneck** (`[96:192)`), which sufficed for low-rank PrOntoQA text (`0.6724` vs `0.7900`, `+14.89%`) and early Prose+Lua (`+11.64%` at 20M) but capped high-entropy Prose+Lua capacity by 80–100M.
   - **Frozen `B0 = 22.63` RMSNorm damping:** Holding `x[:, 511] = 22.63` fixed pinned every layer's RMSNorm denominator to `>= 1.0`, shrinking small free-complement activations across all 8 layers and causing the `-7.75%` structural drag seen in `Gs_rsmuon` (`eff_rank = 85.1` vs `141.5` in `S_rsmuon`).

## Next High-Leverage Experiments (Using Already-Cached Donor Bundles)

Because `hula-stage0-donor-bundles` is already cached on Modal, v2 runs skip donor capture completely (~$0.35 per 100M arm on 1× H100):

1. **Unplug the 220× readout bottleneck (`v2a`):** Match `final_norm[free]` to `final_norm[readout]` (or scale `tok_emb[:, readout]` so `final_norm` starts at `1.0` across `[96:510)`), raise `tok_emb[:, free]` std (`0.02 → 0.05`), and keep small nonzero init on `wo`/`w_down` free-complement rows (or verify Step-0 loss stays `< 3.30` Prose+Lua while `del_free_ppl_mult` rises from `1.02×` to `5–10×`).
2. **Eliminate permanent `B0 = 22.63` RMSNorm damping (`v2b`):** Either anneal/unfreeze the ballast rail after early training (e.g. `10–20M` tokens) or lower `b0` (`22.6 → 4–6`) with `shared_tied` (`96` dims instead of `192`, leaving `81%` free capacity instead of `62%`), and test **`E_rsmuon`** (100%-mapped 3-donor Emb-Only + NorMuon, zero rail drag) as the critical missing control alongside `G_rsmuon_v2`.
