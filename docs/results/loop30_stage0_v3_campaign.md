# Loop30 Stage-0 v3 Campaign: Mechanism Controls, Compiler Upgrades & Fresh-Seed 300M Confirmation

**A two-phase `1.99` H100-hour campaign (`Phase 1`: 8 arms × `100M` + 250-step SFT probes on seed `1729`, `1h10m`; `Phase 2`: 3 arms × `300M` + 500-step SFT on fresh seed `1730`, `49m51s`; total `~$8.00` on Modal, reusing cached `hula-stage0-donor-bundles` with zero donor recapture).**

### Five Headline Discoveries

1. **`G` replicated decisively on a fresh seed (`1730`) at 300M tokens:** Both `G_v2_wide` (`+2.27%` Prose+Lua `[+1.76, +2.93]`, `+2.37%` `wloss_no_pqa`, `89 vs 58` `lua1200`) and **`G_v3_best`** (**`+2.48%` Prose+Lua `[+1.94, +3.15]`**, **`+2.45%` `wloss_no_pqa`**, **`93 vs 58` `lua1200`** [`+2.92 pp [+1.75, +4.17]`], `37 vs 17` on the pre-registered `1,086` non-identified pairs) passed all `recipient_eval` gates against fresh-seed Scratch NorMuon (`S_rsmuon`), while replicating the massive SFT anti-forgetting breakthrough (**`+9.5%` BPB drift for `G_v3_best` vs `+39.3%` collapse for Scratch — `4.1×` less catastrophic forgetting, `+23.33%` `[+21.50, +25.47]` post-SFT Prose+Lua BPB!**).
2. **`G_v3_best` (multi-horizon `delta=1,2,4,8,16` + closed-form asymmetric induction heads + `n_proto=512`) beat `G_v2_wide` on multi-hop pointer chasing & post-SFT retention on fresh seed `1730`:**
   - **Identical-first-lookup pointer stress test (`1,200` pairs):** **`19/1200` vs `7/1200` (`+1.00 pp`, 95% CI `[+0.25, +1.83]`, `18` gained / `6` lost)** — **`11/400` vs `1/400`** on 2-hop chasing (`+2.50 pp [+1.00, +4.25]`) and **`14/600` vs `3/600`** on `sum` accumulation (`+1.83 pp [+0.50, +3.17]`), holding **`17 vs 11`** after 500-step SFT.
   - **Post-SFT retention:** Beat `G_v2_wide` by **`+0.76%` Prose+Lua BPB (`[+0.32, +1.25]`, `1.1952` vs `1.2044`)**, with `eff_rank` rising slightly during SFT (`153.9 → 154.2`) vs Scratch collapsing (`140.5 → 114.1`).
   - Edged `G_v2_wide` on 300M Prose+Lua (`1.09110` vs `1.09345`), `wloss_no_pqa` (`2.16493` vs `2.16670`), and every active `lua1200` family (`93` vs `89`, `432` vs `408` sides; trailed `33 vs 41` on the smaller `lua600` subset).
3. **Strongest rail-free embedding baseline (`E512_dual_emb`) closed 85% of the pretraining BPB gap, yet STILL collapsed `5×–10×` worse under SFT:** Filling all 512 tied columns from 384d pure-embedding GPA + 128d orthogonalized `lm_head` GPA jumped `100M` Prose+Lua from `1.21883` (`E384`) to **`1.20058`** (`+3.61%` over Scratch). Yet `G_v2_wide` (`+0.65% [+0.17, +1.18]`, `wloss +0.97%`) and `G_v3_attn_induct` (`+0.80% [+0.31, +1.39]`, `wloss +0.86%`) **still passed `recipient_eval` against it**, and under 250-step SFT `E512_dual_emb` drifted **`+16.9%`** vs **`+1.6%–+3.5%`** for `G` (`+12.4%–+13.8%` post-SFT BPB win for `G`).
4. **Mechanism controls cracked *why* `G` works:** Holding `tok_emb`, `final_norm`, free init, and depth `0`/`8` endpoints bit-for-bit identical, both `G_same_tok_shuf` (`91.3%` of non-initial fit tokens shuffled across passages at depths 1–7: `1.19111` BPB, `+3.2%` SFT drift) and `G_lin_interp` (linear depth interpolation at depths 1–7: `1.19439`, `+3.5%` SFT drift) matched `G_v2_wide` (`1.19274`, `+2.9%` drift) on 100M BPB and SFT stability. This proves the pretraining & anti-forgetting anchor comes primarily from **compiling a working Step-0 end-to-end functional body (`H_0 → H_L`) with equalized dual-organ readout**, while true donor trajectories + induction heads add extra `wloss_no_pqa`, rank (`150.8`), and multi-hop pointer chasing (`5`/`3` vs `1` at 100M; `19` vs `7` at 300M).
5. **Architecture & rail ablations pinpointed the sweet spot:** `rank = 96` (`dual_tied`, 318 free dims, 50/50 KO `8.7×/7.3×`) beat `G_r128_dual` (`1.19675`, starved free KO `17.8×/3.7×`) and `G_r160_shared` (`1.19103`, over-concentrated `KO = 852×`, lowest `G` rank `129.9`, worst `G` SFT drift `+5.0%`). Releasing the ballast rail at `20M` (`G_unfreeze_20m`) cut SFT drift even further to **`+1.6%`** (`+1.35% [+1.06, +1.70]` vs `G_v2_wide`, `SpineCos = +0.4835`), though trailing `G_v3_attn_induct` on reserved BPB, Lua/ptr, and `bridge_val`.

[Phase-1 Audit](../audits/loop30_stage0_v3_phase1_v1.json) · [Phase-2 Audit](../audits/loop30_stage0_v3_phase2_300m_s1730_v1.json) · [Phase-1 Modal Run](https://modal.com/apps/nicksledgian/main/ap-8aGpP45JSBWZEMA2i7UcDm) · [Phase-2 Modal Run](https://modal.com/apps/nicksledgian/main/ap-K3UqUVmTh7Jk8J364uFyLI) · [Compiler](../../shared/spectral_graft/stage0_loop30.py) · [Worker](../../scripts/loop30_stage0_v3_worker.py)

---

## Phase 1 — 8-Arm 100M Mechanism & Compiler Screen (Seed `1729`, + 250-Step Plain-AdamW SFT Probe)

Exact `100,007,936` positions, `1,984` updates, identical `cursor_hash` verified across all 8 arms, zero donor recapture (`v3_phase1_ef5f3d3205b9`, `70m18s` on 1× H100).

| Arm | Step-0 P+L (`anc_ppl`) | 10M P+L | 80M P+L | **100M P+L** | `wloss_no_pqa` | Reserved | `lua6/12/ptr` | `SpineCos` | `eff_rank` | KO (`sp/fr`) | **SFT250 P+L (`drift`)** | `br_pair` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| `G_v2_wide` | 3.295 (649) | 1.917 | 1.243 | 1.19274 | **2.36872** | 1.09890 | 4 / 7 / **5** | +0.468 | 141.9 | 8.7× / 7.2× | 1.2271 (`+2.9%`) | 8.8% |
| `G_same_tok_shuf` | 3.283 (702) | 1.949 | 1.241 | 1.19111 | 2.37026 | **1.08401** | 1 / 3 / 1 | +0.464 | 145.6 | 10.8× / 7.7× | 1.2290 (`+3.2%`) | 8.6% |
| `G_lin_interp` | 3.275 (749) | 1.890 | 1.247 | 1.19439 | 2.37530 | 1.08783 | 4 / **8** / 1 | +0.467 | 147.9 | 8.7× / 7.4× | 1.2360 (`+3.5%`) | 9.8% |
| `G_unfreeze_20m` | 3.295 (649) | 1.922 | 1.239 | 1.19106 | 2.37200 | 1.10456 | 2 / 7 / 1 | **+0.484** | 143.0 | 6.2× / 4.5× | **1.2106 (`+1.6%`)** | 8.0% |
| `G_r128_dual` | 3.324 (613) | 1.906 | 1.245 | 1.19675 | 2.37279 | 1.09046 | 4 / 6 / 0 | +0.437 | 145.1 | 17.8× / 3.7× | 1.2301 (`+2.8%`) | **10.0%** |
| `G_r160_shared` | 3.434 (829) | 1.951 | 1.240 | **1.19103** | 2.37129 | 1.11536 | **8** / 6 / 0 | +0.416 | 129.9 | 852× / 12.8× | 1.2506 (`+5.0%`) | 8.6% |
| **`G_v3_attn_induct`** | **3.270 (635)** | **1.886** | **1.234** | **1.19103** | 2.37123 | 1.09298 | 5 / **8** / 3 | +0.469 | **150.8** | **8.7× / 7.3×** | 1.2293 (`+3.2%`) | 9.4% |
| `E512_dual_emb` | 3.713 (3666) | 2.086 | 1.247 | 1.20058 | 2.39192 | 1.12486 | 0 / 7 / 0 | -0.006 | 162.9 | 8.3× / 8.5× | 1.4037 (`+16.9%`) | 9.8% |

### Key Phase-1 Paired Contrasts vs `E512_dual_emb`

| Arm vs `E512_dual_emb` | 100M P+L Gain (95% CI) | `wloss_no_pqa` | Reserved | `advance` | Post-SFT P+L Gain (95% CI) | Drift Delta |
|---|---:|---:|---:|---|---:|---:|
| **`G_v3_attn_induct`** | **`+0.80%`** `[+0.31, +1.39]` | `+0.86%` | `+2.83%` | **True** | **`+12.42%`** `[+10.92, +14.14]` | `-13.70 pp` |
| `G_unfreeze_20m` | `+0.79%` `[+0.34, +1.30]` | `+0.83%` | `+1.80%` | **True** | **`+13.76%`** `[+12.22, +15.51]` | `-15.28 pp` |
| `G_v2_wide` | `+0.65%` `[+0.17, +1.18]` | `+0.97%` | `+2.31%` | **True** | `+12.58%` `[+11.09, +14.21]` | `-14.03 pp` |
| `G_same_tok_shuf` | `+0.79%` `[+0.33, +1.33]` | `+0.91%` | `+3.63%` | **True** | `+12.44%` `[+11.02, +14.03]` | `-13.73 pp` |
| `G_lin_interp` | `+0.52%` `[+0.06, +1.00]` | `+0.69%` | `+3.29%` | **True** | `+11.95%` `[+10.64, +13.40]` | `-13.43 pp` |
| `G_r128_dual` | `+0.32%` `[-0.19, +0.92]` | `+0.80%` | `+3.06%` | False | `+12.37%` `[+10.79, +14.14]` | `-14.12 pp` |

---

## Phase 2 — Fresh-Seed (`1730`) 300M Confirmation & 500-Step SFT Plasticity Test

Exact `300,056,576` positions (`5,952` updates) on **fresh seed `1730`** (`v3_phase2_900c11ea7371`, `49m51s` on 1× H100), promoting **`G_v3_best = G_v3_attn_induct`** (`rank=96`, `dual_tied`, multi-horizon `delta=1,2,4,8,16` + closed-form asymmetric induction heads + `n_proto=512`, frozen `b0=5.0` rail) against `G_v2_wide` and `S_rsmuon`.

### Pretraining Results at 300M (Seed `1730`)

| Arm | Prose+Lua BPB | Prose | Lua | `wloss_no_pqa` | Reserved | `lua600` | `lua1200` (`prim 1086`) | `ptr_stress` (`2h / 4h / sum`) | `SpineCos` | `eff_rank` | KO (`sp/fr`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `S_rsmuon` | 1.11885 | 1.2422 | 0.9294 | 2.21934 | 1.10121 | 28/600 | 58/1200 (`17`) | 5/1200 (`2 / 2 / 5`) | -0.014 | 140.5 | 2.0× / 13.4× |
| `G_v2_wide` | 1.09345 | 1.2190 | 0.9006 | 2.16670 | **1.02021** | **41/600** | 89/1200 (`35`) | 7/1200 (`1 / 2 / 3`) | +0.436 | 152.8 | 10.7× / 22.2× |
| **`G_v3_best`** | **1.09110** | **1.2169** | **0.8980** | **2.16493** | 1.02211 | 33/600 | **93/1200 (`37`)** | **19/1200 (`11 / 5 / 14`)** | **+0.436** | **153.9** | **10.5× / 23.7×** |

### 500-Step Plain-AdamW SFT Plasticity & Anti-Forgetting (Seed `1730`)

| Arm (Post-SFT 500 steps) | Post-SFT P+L (`drift`) | Post-SFT Reserved | `br_pair` (`item`) | `lua_trace` val | `lua600` | `lua1200` | `ptr_stress` | Post-SFT `SpineCos` | Post-SFT `eff_rank` | `rail_drift` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_rsmuon` | 1.55897 (`+39.3%`) | 1.44640 | 13.6% (`39.9%`) | 5/100 (`16.7%`) | 22/600 | 31/1200 | 4/1200 | -0.008 | 114.1 | — |
| `G_v2_wide` | 1.20441 (`+10.1%`) | **1.12024** | 13.6% (`38.9%`) | 6/100 (`17.0%`) | 35/600 | **71/1200** | 11/1200 | +0.413 | 153.7 | 0.00098 |
| **`G_v3_best`** | **1.19523 (`+9.5%`)** | 1.13012 | 13.0% (**`40.4%`**) | **9/100 (`19.3%`)** | **36/600** | 61/1200 | **17/1200** | **+0.417** | **154.2** | **0.00091** |

### Key Paired Contrasts at 300M (Seed `1730`)

| Contrast | 300M P+L Gain (95% CI) | `wloss_no_pqa` | `advance` | `lua1200` (`prim 1086`) | `ptr_stress` (95% CI pp) | Post-SFT P+L Gain (95% CI) |
|---|---:|---:|---|---|---|---|
| **`G_v3_best` vs `S_rsmuon`** | **`+2.48%`** `[+1.94, +3.15]` | **`+2.45%`** | **True** | **`+2.92 pp`** `[+1.75, +4.17]` (`+1.84 pp`) | **`+1.17 pp`** `[+0.50, +1.84]` (`19 vs 5`) | **`+23.33%`** `[+21.50, +25.47]` |
| **`G_v2_wide` vs `S_rsmuon`** | **`+2.27%`** `[+1.76, +2.93]` | **`+2.37%`** | **True** | `+2.58 pp` (`89 vs 58`) | `+0.17 pp` (`7 vs 5`) | **`+22.74%`** `[+20.99, +24.75]` |
| **`G_v3_best` vs `G_v2_wide`** | `+0.21%` `[-0.10, +0.51]` | `+0.08%` | False *(BPB)* | `+0.33 pp` `[-0.92, +1.58]` (`93 vs 89`) | **`+1.00 pp`** **`[+0.25, +1.83]`** (`18/6`) | **`+0.76%`** **`[+0.32, +1.25]`** |

### Two-Seed Summary (`1729` & `1730`, `300M` Tokens, `G` vs Scratch NorMuon)

| Seed | `S_rsmuon` P+L | `G_v2_wide` P+L (`gain`) | `G_v3_best` P+L (`gain`) | `S` → `G` `lua1200` | `S` → `G` `ptr_stress` | `S` → `G` SFT500 Drift |
|---|---:|---:|---:|---|---|---|
| **`1729`** | 1.12420 | 1.08841 (`+3.18%`) | — | `69 → 105` | `2 → 21` | `+29.0% → +12.5%` |
| **`1730`** | 1.11885 | 1.09345 (`+2.27%`) | **1.09110 (`+2.48%`)** | `58 → 89` (`v2`) / **`93` (`v3`)** | `5 → 7` (`v2`) / **`19` (`v3`)** | `+39.3% → +10.1%` (`v2`) / **`+9.5%` (`v3`)** |

- **Iso-loss crossings on seed `1730`:** `G_v3_best` crossed `S_rsmuon`'s final 300M Prose+Lua at `260.2M` (`1.153×`; `G_v2_wide` at `262.3M`, `1.144×`) and crossed `G_v2_wide`'s final 300M Prose+Lua at `294.5M`.
- **Why `G_v3_best` is the new default `G` recipe:** Compiling closed-form multi-horizon (`delta = 1, 2, 4, 8, 16`) + asymmetric induction heads (`Q(u_t)·K(u_{s-1})`) + `512` SwiGLU prototypes adds **zero extra parameters, zero inference cost, and zero donor recapture**, beats `G_v2_wide` significantly on multi-hop pointer chasing (`19 vs 7`, `2-hop: 11 vs 1`, `sum: 14 vs 3`) and post-SFT retention (`+0.76% [+0.32, +1.25]`), and edges `G_v2_wide` on Prose+Lua BPB, `wloss_no_pqa`, effective rank, and `lua1200`.
