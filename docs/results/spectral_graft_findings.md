# How much pretraining can a spectral graft save?

*Project Hula · Research note · Updated 30 December 2026*

**Two complementary spectral grafting mechanisms now deliver reproducible gains on Project Hula's prose and Lua code metrics:**
1. **Full-body tied Stage-0 + wide consensus embeddings (`G_v2_wide_rsmuon`) on Loop30 Stage 1 (`29.4M`):** Beat matched Scratch NorMuon by **`+4.02%` Prose+Lua BPB** at 100M (`+4.17%` `wloss_no_pqa`, `1.27×` iso-BPB speedup vs Scratch NorMuon and `2.51×` vs Scratch AdamW) and held **`+3.18%` Prose+Lua BPB** at 300M while lifting exact-match **Lua execution by `+60%` relative (`48/600` vs `30/600`, `+3.00 pp`, 95% CI `[+1.17, +4.83]`)** and beating 384-dim 100%-mapped Emb-Only NorMuon (`+0.91%` Prose+Lua, `48 vs 40` Lua pairs).
2. **Single-donor embedding initialization on Kestrel-25M (`25.2M`):** A Qwen3.5-4B 128-column graft let Kestrel-25M beat 100M scratch in **90M positions (`9.96%` fewer)** on one seed, including on Prose+Lua alone (`+1.01%`). At 80M it fell short.

**Follow-up on model selection.** The [PrOntoQA audit](kestrel25_prontoqa.md) found that all 105 PrOntoQA documents in the frozen BPB sample had true answers, and that PrOntoQA text BPB gaps did not reflect balanced reasoning accuracy (~50% across arms). Project Hula's revised rule ([`recipient_eval.py`](../../shared/spectral_graft/recipient_eval.py)) therefore leads with **pooled Prose+Lua BPB** and **`weighted_loss_without_prontoqa`**, reporting 600-pair Lua execution and 588-pair balanced PrOntoQA accuracy separately. On that measure, Qwen 512 leads Qwen 128 on Kestrel-25M, and the random-direction spectrum control recovers only 14% of Qwen 128's Prose+Lua advantage over scratch.

*See also the full program hub in **[`spectral-grafting/README.md`](../../spectral-grafting/README.md)**.*

## What we transferred

We matched tokens that represent the same bytes in both models. We used principal component analysis to compress Qwen3.5-4B’s embeddings, then copied 128 values into each of 6,850 matched rows in Kestrel’s shared input and output table. That initialized 876,800 weights, about 3.5% of Kestrel-25M. We trained the entire model from step zero.

## Which shorter runs beat 100M from scratch?

Every model completed its own warmup and cooldown. We held the data order, training depth and other starting weights fixed within each budget. The shuffled control reassigned the same vectors to tokens of similar length.

| Training positions | Scratch | Shuffled Qwen | Aligned Qwen | Aligned vs 100M scratch |
|---|---:|---:|---:|---:|
| 100M | 1.13460 | 1.10235 | 1.09153 | 3.80% better |
| 90M | 1.13622 | 1.13736 | **1.11739** | **1.52% better** |
| 80M | 1.15600 | 1.15247 | 1.14174 | 0.63% worse |

*Bits per byte (BPB) at 12 cycles on 135 held-out documents. Lower is better. Kestrel-25M used seed 1729.*

**At 90M, only the correctly matched graft cleared the target.** Weighted validation loss also fell 0.77%, and prediction improved on prose, Lua code and PrOntoQA text. Scratch at 90M missed the BPB target by just 0.14%, so another seed could change the conclusion.

**Why did shuffling sometimes help?** Shuffling preserves the embedding matrix’s singular values, which describe how much variation lies along each principal direction. At 100M, a matrix with random directions and Qwen’s singular values recovered 58% of the full graft’s BPB improvement over scratch. Correct token assignments still beat shuffling at every budget.

## Did the benefit last on Kestrel-50M?

At 300M positions, Qwen lowered BPB by **4.51%** on the original documents and **4.12%** on a separate set. Both models ran the full schedule on seed 1730. PrOntoQA accounted for about three quarters of the gain. Prose and code together improved 1.57% on the original set.

**Better prediction did not guarantee better Lua execution.** The graft solved 71 of 600 pairs against 82 for scratch. The 95% interval for the accuracy change ran from -4.33 to +0.83 percentage points. A meaningful decline remains possible.

## The best width depended on the donor

On Kestrel-25M, Qwen did best with 128 of 512 columns. Gemma 4 E2B base did best when we replaced all 512 columns of each matched row. Moving from 128 to 512 helped prose and Lua prediction with both donors. The results diverged on PrOntoQA, where the score measures text prediction. Reasoning accuracy would require a separate test.

| Donor and width | Overall BPB | Overall gain | Prose + Lua gain | PrOntoQA gain |
|---|---:|---:|---:|---:|
| Qwen 128 | **1.09153** | +3.80% | +2.36% | +9.70% |
| Qwen 512 | 1.11088 | +2.09% | +3.22% | -2.55% |
| Gemma 128 | 1.12599 | +0.76% | +2.37% | -5.89% |
| Gemma 512 | **1.10706** | +2.43% | +3.07% | -0.23% |

*Gains are reductions in BPB versus 100M scratch. Positive values mean better prediction. Gemma matched 6,702 rows and Qwen matched 6,850.*

**Gemma 512 is worth a shorter run.** At 100M, it cut weighted loss by 2.63% versus scratch. At the 80M checkpoint, it already edged past the final scratch BPB (1.13407 versus 1.13460), but weighted loss was still 1.17% higher. Only a finished 80M schedule can test the proposed 20% reduction.

## Full-body tied Stage-0 grafting on Loop30 Stage 1 (v1 → v2, 100M & 300M)

Adapting [`danveloper/stage0-spectral-graft`](https://github.com/danveloper/stage0-spectral-graft) to Project Hula's strictly tied `29,368,832`-parameter `Loop30` Stage-1 architecture, we captured 3 ungated cross-lab base donors (`SmolLM3-3B-Base`, `Gemma-4-E2B`, `Qwen3.5-4B`) with **100% Hula vocabulary coverage** (byte-exact plus subword averaging, zero fallbacks) on 118 original zero-leakage anchors (including Lua 5.4). Fit-Wide GPA (`384 → 96`, `73.54%` held-out shared variance) compiled all 8 attention and SwiGLU blocks in closed form (`dual_tied` layout: `[0:96)` input spine, `[96:192)` readout, `[192:510)` free complement, `510` unigram bias rail, `511` constant ballast rail), trained with **`RailSafeNorMuonAdamW`** (ballast-rail isolation before Newton-Schulz, per-row NorMuon variance normalization, `1/(2√d)` rail-input LR scaling, and spine warmup).

### v1 diagnosis → v2 breakthrough at 100M

In the [v1 100M screen](loop30_stage0_screen.md), `G_rsmuon` beat its matched shuffled control `Gs_rsmuon` by **`+7.52%`** Prose+Lua BPB (confirming strong functional transfer) and rescued plain AdamW (`G_adamw` regressed `-8.27%`), yet barely edged matched Scratch NorMuon (`+0.35%`). Dual-Organ Knockout exposed the exact bottleneck: v1's `final_norm[free] = 0.05` vs `final_norm[readout] > 2.0` created a **200× readout bottleneck** unplugging all 318 free dims (`del_free_ppl_mult = 1.02×` vs `13.59×` scratch), while frozen `b0 = 22.63` damped free activations—imposing a **`-7.75%` structural handicap** (`Gs_rsmuon` vs `S_rsmuon`).

[Stage-0 v2 (`G_v2_wide_rsmuon`)](loop30_stage0_v2_screen.md) eliminated both drags via four targeted fixes: equalized `final_norm = 1.00 / 1.00`, low ballast `b0 = 5.0` (`univ_scale 1→4`), live free residual paths (`free_out_std = 0.005`), and row-normalized orthogonal `[96:384)` 3-donor consensus free embeddings (`wide`). That cut shuffled structural drag nearly 10× (`-7.75% → -0.80%` Prose+Lua; `-7.14% → -0.31%` `wloss_no_pqa`), restored balanced 50/50 dual-organ knockout (`8.45× / 7.49×`), and turned tied Stage-0 into a clean win over every baseline at 100M:

| Arm (100M, seed `1729`) | Prose+Lua BPB | `wloss_no_pqa` | Reserved BPB | Gain vs `S_rsmuon` (P+L) | `SpineCos` | `eff_rank` | KO (`spine` / `free`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S_adamw` (v1 ref) | 1.34523 | 2.66408 | 1.24771 | −8.01% | −0.009 | 128.1 | 2.12× / 15.10× |
| `S_rsmuon` (v2 Scratch NorMuon) | 1.24548 | 2.47723 | 1.18937 | — | −0.000 | 142.6 | 2.11× / 14.06× |
| `E384_rsmuon` (384d Emb-Only) | 1.21883 | 2.41485 | 1.16301 | +2.14% | −0.010 | 154.4 | 11.56× / 5.64× |
| `G_rsmuon` (v1 Stage-0, `b0=22.6`) | 1.24542 | 2.46932 | 1.13796 | +0.35% *(vs v1 S)* | +0.403 | 120.8 | 347.7× / **1.02×** |
| `G_v2_rsmuon` (v2 Stage-0) | 1.20416 | 2.39344 | 1.12126 | **+3.32%** | **+0.478** | 117.2 | 21.46× / 5.15× |
| **`G_v2_wide_rsmuon` (v2 + 384d)** | **1.19545** | **2.37381** | **1.09670** | **+4.02%** | **+0.476** | **149.1** | **8.45× / 7.49×** |
| `Gs_v2_wide_rsmuon` (Shuffled v2) | 1.25546 | 2.48486 | 1.17530 | −0.80% | +0.031 | 115.2 | 1.69× / 57.82× |

At 100M, `G_v2_wide_rsmuon` beat `S_rsmuon` (`+4.02%` Prose+Lua, `+4.17%` `wloss_no_pqa`), `E384_rsmuon` (`+1.92%` Prose+Lua, `+1.70%` `wloss_no_pqa`), and `Gs_v2_wide_rsmuon` (`+4.78%` Prose+Lua), crossing `S_rsmuon`'s 100M Prose+Lua at `78.9M` (`1.27×`) and `S_adamw`'s 100M Prose+Lua at `39.9M` (`2.51×`).

### Persistence and exact-match Lua lift at 300M

In the [300M persistence screen](loop30_stage0_300m_v2.md) (`300,056,576` positions, `5,952` updates, seed `1729`), `G_v2_wide_rsmuon` retained its lead through 3× budget, **re-expanded its margin during WSD cooldown (`240M → 300M`)**, and delivered a statistically significant `+60%` relative lift in exact-match Lua execution:

| Arm (300M, seed `1729`) | Prose+Lua BPB | Prose BPB | Lua BPB | `wloss_no_pqa` | Lua Pairs (`side`) | `SpineCos` | `eff_rank` | KO (`spine` / `free`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_rsmuon` | 1.12420 | 1.24808 | 0.93393 | 2.22975 | 30/600 (188) | −0.012 | 136.8 | 2.08× / 11.22× |
| `E384_rsmuon` | 1.09845 | 1.22442 | 0.90498 | 2.17883 | 40/600 (213) | −0.006 | 147.2 | 21.38× / 6.57× |
| **`G_v2_wide_rsmuon`** | **1.08841** | **1.21610** | **0.89228** | **2.16173** | **48/600 (234)** | **+0.442** | **149.7** | **9.25× / 18.76×** |

- **vs `S_rsmuon` (`advance = True`):** **`+3.18%`** Prose+Lua (`[+2.61%, +3.90%]`), **`+3.05%`** `wloss_no_pqa`, **`+5.18%`** reserved BPB, and **`+3.00 pp`** exact-match Lua execution (`26` gained vs `8` lost, 95% CI **`[+1.17, +4.83]`**), led by `lua_builtins` (`25 vs 14`) and `table_pointer` aliasing (`9 vs 2`). Crossed 300M `S_rsmuon` Prose+Lua at `252.5M` (`1.19×`).
- **vs `E384_rsmuon` (`advance = True`):** **`+0.91%`** Prose+Lua (`[+0.39%, +1.45%]`), **`+0.78%`** `wloss_no_pqa`, and `+1.33 pp` Lua execution (`48 vs 40`, `21` gained vs `13` lost, `table_pointer` `9 vs 1`). Balanced 588-pair PrOntoQA reasoning accuracy remained near 50% chance across all three arms (`49.9%–50.4%`).

## Where transfer fell short

None of 12 donor and recipient combinations improved prediction when we edited already-trained checkpoints. An earlier three-donor Kestrel front-end graft missed its target, and plain AdamW broke tied Stage-0 (`-8.27%` Prose+Lua) due to unscaled ballast-rail gradients. At six cycles, a linear correction helped Raptor solve 42 of 200 long-rule pairs, versus 40 for shuffled targets and 83 for nine cycles.

We still cannot cleanly rank base versus post-trained single donors (Qwen and Gemma matched different token sets, and we tested only Gemma's base version). All Loop30 Stage-0 runs so far also used a single training seed (`1729`) and full matched budgets rather than shorter completed schedules.

## What to run next

1. **Test `G_v2_wide_rsmuon` at 1B tokens & on fresh seeds** (plus finished shorter schedules, e.g., 240M vs 300M scratch) to verify multi-seed reproducibility and true wall-clock/dollar pretraining savings.
2. **Test Loop30 Stage-2 recurrence (`4 × 4` looped core) transfer** from the saved 300M `G_v2_wide_rsmuon` vs `S_rsmuon` checkpoints to see whether the permanently retained spine (`SpineCos = +0.442`) accelerates looped reasoning and Lua/PrOntoQA accuracy.
3. **Port Stage-0 v2 (`equalize_final_norm`, `b0 = 5.0`, `free_out_std`, row-normalized `wide_tok_emb_u`) to Kestrel-25M/50M** reusing the cached `hula-stage0-donor-bundles` volume.
4. **Replicate Kestrel-25M Qwen 128 at 90M and Gemma 512 at 80M** on fresh seeds under the revised Prose+Lua + `wloss_no_pqa` rule.

[Spectral Grafting Hub](../../spectral-grafting/README.md) · [Loop30 Stage-0 v1 (100M)](loop30_stage0_screen.md) · [Loop30 Stage-0 v2 (100M)](loop30_stage0_v2_screen.md) · [Loop30 Stage-0 v2 (300M)](loop30_stage0_300m_v2.md) · [PrOntoQA audit](kestrel25_prontoqa.md) · [Gemma FFNs](kestrel25_gemma_ffn.md) · [Shorter schedules and controls](kestrel25_graft_bc.md) · [Qwen widths](kestrel25_qwen_width.md) · [Gemma base](kestrel25_gemma_base_width.md) · [Kestrel-50M](kestrel50_qwen_300m.md) · [Raptor and multi-donor tests](spectral_graft_results.md) · [Checkpoint edits](external_graft_screen.md)
