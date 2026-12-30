# Loop30 Stage-1 Stage-0 v2 Persistence & Lua Execution Test (300M)

**At 3× the screen budget (`300,056,576` positions, `5,952` updates), Stage-0 v2 + 384d wide consensus free embeddings (`G_v2_wide_rsmuon`) retained a decisive lead over both matched Scratch NorMuon (`S_rsmuon`) and 384-dim 100%-mapped Emb-Only NorMuon (`E384_rsmuon`), while delivering a statistically significant `+60%` relative lift in exact-match Lua execution (`48/600` vs `30/600`, `+3.00 pp`, 95% CI `[+1.17, +4.83]`) and permanent spine integration (`SpineCos = +0.442`, `KO = 9.25× / 18.76×`, `eff_rank = 149.7`, `0.00000` rail drift).**

Both key contrasts passed every `recipient_eval.py` promotion check (`advance = True`, `flags = []`), and `G_v2_wide_rsmuon`'s Prose+Lua margin over both baselines **re-expanded during WSD cooldown** (`240M → 300M`).

[Audited measurements and hashes](../audits/loop30_stage0_300m_v2.json) · [100M v2 Screen](loop30_stage0_v2_screen.md) · [100M v1 Screen](loop30_stage0_screen.md) · [Completed Modal run](https://modal.com/apps/nicksledgian/main/ap-F6a5Il2LVHpg3Rgpvgasb1)

## 300M-Position Results (3 Paired Arms, Seed `1729`, Pinned `kestrel_v3`)

Compute: `2300.4s` (`38m20s` = **`0.639` H100-hours**, ~$2.52 on Modal, batch `5d68ddee79e54c2d910ca4f213d9bfdf`; schedule: `9M` warmup, `60M` easy-split end, `90M` batch ramp `32K → 64K`, `240M` cooldown start).

| Arm | Prose+Lua BPB | Prose BPB | Lua BPB | `wloss_no_pqa` | Legacy BPB | Reserved BPB | Lua Pairs (`side`) | PrOntoQA Acc (`both`) | `SpineCos` | `dial_resid` | `eff_rank` | KO (`spine` / `free`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_rsmuon` | 1.12420 | 1.24808 | 0.93393 | 2.22975 | 1.07054 | 1.10853 | 30/600 (188) | 50.4% (35) | -0.012 | 62.2% | 136.8 | 2.08× / 11.22× |
| `E384_rsmuon` | 1.09845 | 1.22442 | 0.90498 | 2.17883 | **1.00480** | **1.04474** | 40/600 (213) | 49.9% (0) | -0.006 | 43.8% | 147.2 | 21.38× / 6.57× |
| **`G_v2_wide_rsmuon`** | **1.08841** | **1.21610** | **0.89228** | **2.16173** | 1.01043 | 1.05112 | **48/600 (234)** | 50.1% (1) | **+0.442** | **51.0%** | **149.7** | **9.25× / 18.76×** |

### Key Paired Contrasts (`recipient_eval.py`)

| Contrast | Prose+Lua Gain (95% CI) | `wloss_no_pqa` | Lua Exec Delta (95% CI pp) | Gained / Lost | PrOntoQA BPB | `advance` |
|---|---:|---:|---:|---:|---:|---|
| **`G_v2_wide` vs `S_rsmuon`** | **+3.18%** `[+2.61, +3.90]` | **+3.05%** | **+3.00 pp** `[+1.17, +4.83]` | **26 / 8** | +14.22% | **True** |
| **`G_v2_wide` vs `E384_rsmuon`** | **+0.91%** `[+0.39, +1.45]` | **+0.78%** | **+1.33 pp** `[-0.50, +3.33]` | **21 / 13** | -6.91% | **True** |
| **`E384_rsmuon` vs `S_rsmuon`** | **+2.29%** `[+1.81, +2.86]` | **+2.28%** | **+1.67 pp** `[0.00, +3.33]` | 18 / 8 | +19.76% | **True** |

*Note:* `E384_rsmuon` had lower PrOntoQA text BPB (`0.7348` vs `0.7856`, explaining its `-0.56%` legacy/reserved BPB edge over `G_v2_wide_rsmuon`), while all three arms remained at 50% chance on balanced 588-pair PrOntoQA reasoning accuracy (`49.9%–50.4%`). On every non-PrOntoQA metric (Prose BPB, Lua BPB, `wloss_no_pqa`, and Lua execution), `G_v2_wide_rsmuon` led cleanly.

### Exact-Match Lua Execution by Category (600 Pairs = 1,200 Programs)

| Category | Pairs | `S_rsmuon` | `E384_rsmuon` | `G_v2_wide_rsmuon` |
|---|---:|---:|---:|---:|
| `lua_builtins` | 100 | 14 (side 48) | 21 (side 60) | **25 (side 65)** |
| `table_pointer` | 100 | 2 (side 52) | 1 (side 50) | **9 (side 63)** |
| `numeric_for` | 100 | 7 (side 47) | **11 (side 64)** | 7 (side 59) |
| `lua_truthiness` | 100 | 7 (side 26) | 7 (side 22) | 7 (**side 30**) |
| `local_functions` | 100 | 0 (side 9) | 0 (side 9) | 0 (**side 13**) |
| `local_state` | 100 | 0 (side 6) | 0 (side 8) | 0 (side 4) |
| **TOTAL** | **600** | **30 (side 188)** | **40 (side 213)** | **48 (side 234)** |

### Prose+Lua Trajectory (0M → 300M) & Iso-Loss Speedups

| Tokens | `S_rsmuon` | `E384_rsmuon` | `G_v2_wide_rsmuon` | `G_v2_wide` vs `S` | `G_v2_wide` vs `E384` | `G_v2_wide` `SpineCos` / `eff_rank` |
|---:|---:|---:|---:|---:|---:|---|
| 0M | 4.06137 | 4.23250 | **3.29537** | +18.86% | +22.14% | +0.783 / 12.6 |
| 9M | 2.39003 | 2.30154 | **2.11446** | +11.53% | +8.13% | +0.440 / 79.7 |
| 20M | 2.00959 | 1.63526 | **1.49310** | +25.70% | +8.69% | — |
| 50M | 1.42355 | 1.34926 | **1.32097** | +7.21% | +2.10% | +0.450 / 133.7 |
| 100M | 1.26665 | 1.22775 | **1.21796** | +3.84% | +0.80% | +0.467 / 134.7 |
| 150M | 1.21332 | 1.18247 | **1.17686** | +3.00% | +0.47% | +0.460 / 139.3 |
| 200M | 1.18434 | 1.15810 | **1.15204** | +2.73% | +0.52% | +0.446 / 145.8 |
| 230M | 1.17531 | 1.14974 | **1.14654** | +2.45% | +0.28% | — |
| 240M (cooldown) | 1.17809 | 1.14966 | **1.14265** | +3.01% | +0.61% | +0.442 / 143.2 |
| 270M | 1.14258 | 1.11391 | **1.10636** | +3.17% | +0.68% | — |
| **300M** | 1.12420 | 1.09845 | **1.08841** | **+3.18%** | **+0.91%** | **+0.442 / 149.7** |

Iso-loss crossings vs 300M `S_rsmuon`:
- `E384_rsmuon`: `260.6M` Prose+Lua (`1.15×`) / `199.1M` overall BPB (`1.51×`).
- **`G_v2_wide_rsmuon`: `252.5M` Prose+Lua (`1.19×`) / `127.1M` overall BPB (`2.36×`).**
