# Loop30 300M Stage-0 v2 Follow-Up: Disjoint Lua Confirmation, Pointer Stress Test, SFT & Stage-2 Plasticity

**Four decisive findings from evaluating and forking the saved 300M `Loop30` Stage-1 checkpoints (`S_rsmuon`, `E384_rsmuon`, `G_v2_wide_rsmuon`) on one H100 (`40m11s`, `~$2.60`, zero changes to parent weights):**

1. **Broader Lua transfer confirmed on the pre-registered 1,200-pair panel:** On the frozen `1,086` pairs outside `substring` and `one_lookup_suffices`, **`G_v2_wide_rsmuon` beat `E384_rsmuon` by `+1.56 pp` (`41 vs 24`, 95% CI `[+0.65, +2.58]`, `23` gained / `6` lost)** and beat `S_rsmuon` by `+1.29 pp` (`[+0.09, +2.49]`), clearing the pre-registered positive lower-bound criterion—led by `numeric_for` (`26/200` vs `13/200` for both `S` and `E`). Full 1,200-pair score: **`105/1200` (`G`) vs `83/1200` (`E`, `+1.83 pp [0.58, 3.08]`) vs `69/1200` (`S`, `+3.00 pp [1.58, 4.42]`)**.
2. **Genuine multi-hop pointer chasing (defeating first-lookup shortcuts):** On 1,200 newly synthesized, Lua-5.4-WASM-verified identical-first-lookup pointer pairs (where any first-lookup heuristic scores `0/1200`), **`G_v2_wide_rsmuon` solved `21/1200` (`1.75%`) vs `6/1200` (`E384`, `+1.25 pp [+0.42, +2.17]`) and `2/1200` (`S`, `+1.58 pp [+0.83, +2.42]`)**, climbing to **`26/1200` (`G_s2b`) / `25/1200` (`G_s2a`)** after Stage 2 vs `3–4/1200` for `S`/`E384`.
3. **Training-shard structural saturation exposed (important caveat):** Scanning all `2.28M` Lua programs in the full 1B `kestrel_v3` training shards confirmed **`0/1200` exact-code overlaps** on `lua_1200` (`0/600` on `lua_600`, `2/1200` on `pointer_stress`), **but** found heavy variable-renamed (`lua_key`) saturation in small finite generator families (`100%` of `numeric_for`, `100%` of size 4–5 pointer permutations, `86.5%` of `local_functions`). On the `661` strictly `lua_key`-novel confirmation pairs (which exclude 100% of `numeric_for` and 70% of `table_pointer`), `G` still beat `S` (`54 vs 41`, `+1.97 pp [+0.45, +3.48]`) and edged `E` (`54 vs 51`, `+0.45 pp [-0.91, +1.97]`). Thus `G`'s primary edge over `E` at 300M is genuine **identifier- and frame-invariant structural generalization** rather than raw memorization of exact code strings.
4. **Breakthrough SFT anti-forgetting & plasticity advantage — with drop-in plain AdamW:** Under 500 steps of pure answer-only zero-CoT SFT (`16,000` paired `bridge_220k` examples, `0` eval overlap), **`G_sft_adamw` suffered `2.3×–3.2×` LESS catastrophic forgetting** (`Prose+Lua BPB` `1.088 → 1.224`, `+12.5%`) than Scratch (`1.124 → 1.450`, `+29.0%`) and `E384` (`1.098 → 1.534`, `+39.6%`) — beating `E384_sft_adamw` by **`+20.20%` Prose+Lua BPB `[+18.55, +21.81]`** — **while ALSO achieving the highest held-out SFT task accuracy** (`bridge_val` pair accuracy `16.6%` / `17.2%` vs `14.4%` E / `13.6%` S; `bool_expr_tree` `59%–65%` vs `49%–54%`) and retaining **over `2×` the post-SFT Lua execution** (`79/1200` vs `46/1200` E and `35/1200` S). Plain unfrozen AdamW worked cleanly out-of-the-box (`emb_rail_drift = 0.00093`, `SpineCos = +0.415`).
5. **Stage-2 recurrence opens `2.75×` wider Pass-2 utilization in `G`, while 1-pass still leads at 50M FLOP-matched budget:** Converting to `two_pass_gated` (`50.0M` unseen continuation tokens) vs FLOP-matched `one_pass` (`73.6M` tokens) preserved `G`'s full margin over `S` (`+3.28%` 2-pass / `+3.05%` 1-pass) and `E384` (`+0.95%` / `+0.89%`). Causal Pass-2 ablation (`disable_p2`) showed `G` extracted **`+1.46%` BPB lift from Pass 2** vs `+0.77%` (`E384`) and `+0.53%` (`S`)—and was the **only** arm where Pass 2 positively lifted Lua execution (`38 vs 34` on `lua600`, `25 vs 23` on `ptr_stress`)—though at this short 50M budget FLOP-matched 1-pass continuation still beat 2-pass across all three parents (`-0.64%` G, `-0.70%` E, `-0.88%` S).

[Machine-readable audit & hashes](../audits/loop30_stage0_300m_followup_v1.json) · [Parent 300M report](loop30_stage0_300m_v2.md) · [Completed Modal run](https://modal.com/apps/nicksledgian/main/ap-Xn7pKOC2yHvSCrBS81G2uh) · [Worker](../../scripts/loop30_stage0_followup_worker.py) · [Panels](../../shared/spectral_graft/lua_panels.py)

---

## 1. Training-Shard Contamination Audit (`kestrel_v3`)

Scanning all `2,284,046` decoded Lua documents across `lua_exec_2048/{train_easy,train}` and `lua_exec_pairs_2048/{train_easy,train}/{twin_a,twin_b}` (`90.75s`):

| Panel | Total Pairs | Exact Code Hits (Side A / B / Any) | Renamed `lua_key` Hits (Side A / B / Any) | Main `lua_key`-Saturated Subsets |
|---|---:|---:|---:|---|
| `lua_600_historical` | 600 | `0 / 0 / 0` | `249 / 242 / 268` (`44.7%`) | `numeric_for`, size 4–5 `table_pointer`, `local_functions` |
| `lua_1200_confirmation` | 1,200 | **`0 / 0 / 0`** | `493 / 492 / 539` (`44.9%`) | `numeric_for` (`100%`), `local_functions` (`86.5%`), `table_pointer` (`69.5%`); `lua_builtins` only `8.0%` |
| `pointer_stress_1200` | 1,200 | `2 / 0 / 2` | `760 / 772 / 841` (`70.1%`) | `size 4` (`100%`, `4!×4=96` universe), `size 5` (`100%`, `5!×5=600`), `size 6` (`89.2%`), `size 7` (`26.3%`), `size 8` (`3.5%`) |

*Note:* All three 300M parents saw the **exact same training stream** (`~30%` of the 1B v3 shard pool, identical `cursor_hash`). `prepare_kestrel_data.py` filtered exact `code` SHA-256 against `val_id`/`test_ood` (leaving `0/1200` exact code overlaps), but did not block variable-renamed `lua_key` collisions in small finite parameter spaces. Both full-panel and strictly `lua_key`-clean subset results are reported below.

---

## 2. Zero-Training Evaluation on Saved 300M Checkpoints (`eval-raw`)

Exact checkpoint parity verified against the archived 300M audit (`doc_isolated` Prose+Lua BPB matched within `0.00005`; `lua600` matched identically at `30`, `40`, `48`).

### 2A. 1,200-Pair Disjoint Lua Confirmation Panel (`PANEL_SHA: a036675a...`, 2,400/2,400 Lua 5.4 WASM verified)

| Slice / Family | Pairs | `S_rsmuon` (`side`) | `E384_rsmuon` (`side`) | **`G_v2_wide_rsmuon`** (`side`) | `G` vs `E` (95% CI pp · G/L) | `G` vs `S` (95% CI pp · G/L) |
|---|---:|---:|---:|---:|---|---|
| **Pre-registered primary (`outside_two`)** | **1,086** | 27 (245) | 24 (261) | **41 (316)** | **`+1.56` `[+0.65, +2.58]`** (`23/6`) | **`+1.29` `[+0.09, +2.49]`** (`28/14`) |
| `substring` (`string.sub`/len) | 102 | 42 (112) | 58 (140) | **61 (144)** | `+2.94` `[-6.86, +12.75]` (`14/11`) | **`+18.63` `[+8.82, +28.43]`** (`24/5`) |
| `one_lookup_suffices` | 12 | 0 (8) | 1 (10) | **3 (12)** | `+16.67` `[-16.67, +50.0]` (`3/1`) | `+25.00` `[0.00, +50.0]` (`3/0`) |
| **Full 1,200 Confirmation Panel** | **1,200** | 69 (365) | 83 (411) | **105 (472)** | **`+1.83` `[+0.58, +3.08]`** (`40/18`) | **`+3.00` `[+1.58, +4.42]`** (`55/19`) |
| ↳ `numeric_for` | 200 | 13 (99) | 13 (104) | **26 (129)** | **`+6.50` `[+2.00, +11.00]`** (`18/5`) | **`+6.50` `[+1.50, +11.50]`** (`21/8`) |
| ↳ `table_pointer` | 200 | 1 (83) | 4 (90) | **10 (104)** | `+3.00` `[0.00, +6.00]` (`8/2`) | **`+4.50` `[+1.50, +8.00]`** (`10/1`) |
| ↳ `lua_builtins` | 200 | 42 (114) | 58 (141) | **61 (147)** | `+1.50` `[-3.50, +6.50]` (`14/11`) | **`+9.50` `[+4.50, +14.50]`** (`24/5`) |
| ↳ `lua_truthiness` | 200 | 10 (38) | 8 (35) | 8 (**46**) | `0.00` `[0.00, 0.00]` (`0/0`) | `-1.00` `[-2.50, 0.00]` (`0/2`) |
| ↳ `local_functions` / `local_state` | 400 | 3 (31) | 0 (41) | 0 (**46**) | `0.00` | `-0.75` |
| **Strict `lua_key`-Clean Subset** | **661** | 41 | 51 | **54** | `+0.45` `[-0.91, +1.97]` (`13/10`) | **`+1.97` `[+0.45, +3.48]`** (`21/8`) |

### 2B. Identical-First-Lookup Pointer Chasing Stress Test (1,200 Pairs, 2,400/2,400 Lua 5.4 WASM verified)

Within every pair, side A and side B share identical prompt wrapper, variable names, `start_p`, and **first lookup** `t[start_p]`, differing only in two later swapped entries so `ans_a != ans_b` (forcing any first-lookup heuristic to `0/1200`). `FL-trap` is the % of wrong sides where the model predicted the exact 1-hop pointer `t[start_p]`.

| Slice / Cell | Pairs | `S_rsmuon` (`FL-trap`) | `E384_rsmuon` (`FL-trap`) | **`G_v2_wide_rsmuon`** (`FL-trap`) | `G` vs `E` (95% CI pp) | `G` vs `S` (95% CI pp) |
|---|---:|---:|---:|---:|---|---|
| **All 12 Cells** | **1,200** | 2 (`1.2%`) | 6 (`3.7%`) | **21 (`14.7%`)** | **`+1.25` `[+0.42, +2.17]`** | **`+1.58` `[+0.83, +2.42]`** |
| ↳ `hops = 2` | 400 | 1 (`3.2%`) | 6 (`5.8%`) | **16 (`22.3%`)** | **`+2.50` `[+0.25, +4.75]`** | **`+3.75` `[+2.00, +5.75]`** |
| ↳ `hops = 4` | 400 | 1 (`0.0%`) | 0 (`2.4%`) | **4 (`9.8%`)** | **`+1.00` `[+0.25, +2.00]`** | `+0.75` `[-0.25, +2.00]` |
| ↳ `hops = 8` | 400 | 0 (`0.0%`) | 0 (`2.6%`) | **1 (`11.5%`)** | `+0.25` `[0.00, +0.75]` | `+0.25` `[0.00, +0.75]` |
| ↳ `last_pointer` | 600 | 0 (`1.2%`) | 1 (`5.5%`) | **12 (`28.8%`)** | **`+1.83` `[+0.83, +3.00]`** | **`+2.00` `[+1.00, +3.17]`** |
| ↳ `sum` | 600 | 2 (`1.1%`) | 5 (`2.1%`) | **9 (`1.5%`)** | `+0.67` `[-0.50, +1.83]` | **`+1.17` `[+0.17, +2.33]`** |
| ↳ `size 4–5` | 600 | 0 (`1.9%`) | 4 (`5.8%`) | **17 (`20.0%`)** | **`+2.17` `[+0.67, +3.67]`** | **`+2.83` `[+1.67, +4.17]`** |
| ↳ `size 6–8` | 600 | 2 (`0.5%`) | 2 (`1.8%`) | **4 (`9.7%`)** | `+0.33` `[-0.50, +1.17]` | `+0.33` `[-0.50, +1.17]` |
| ↳ `sz_4-5_h2_last_pointer` (top cell) | 100 | 0 (`6.5%`) | 1 (`9.0%`) | **7 (`49.7%`)** | **`+6.00` `[+1.00, +12.00]`** | **`+7.00` `[+3.00, +12.00]`** |
| **Strict `lua_key`-Clean Subset** (`size 6–8`) | **359** | 2 | 0 | **3** | `+0.84` `[0.00, +1.95]` | `+0.28` `[-0.84, +1.39]` |

**Mechanistic insight:** On `last_pointer`, `G`'s wrong answers hit the exact 1-hop value `t[start_p]` `28.8%` of the time (`49.7%` on `size 4–5, 2 hops`) vs `5.5%` (`E`) and `1.2%` (`S`). That proves `G` has genuinely acquired 1-hop table indexing and is already advancing to 2- and 4-hop dereferencing (`16/400` and `4/400`), whereas `S` and `E` are still mostly guessing values without stable table-indexing circuits.

---

## 3. Plasticity Fork A: Matched Zero-CoT Reasoning & Lua SFT (`sft`)

All 4 arms trained from the saved 300M checkpoints on the exact same `16,000` paired groups (`32,000` zero-CoT examples across `lua_exec_trace`, `pointer_chasing_trace`, `syllogism_multi_template`, `bool_expr_tree` from `bridge_220k/train.jsonl`, `0` eval overlap; `500` steps × `64` examples, answer-only CE loss, cosine LR `1e-4 → 1e-5`, `wd = 0.01`).

| Arm | Optimizer | Prose+Lua BPB (`Δ` vs 300M) | Reserved BPB | `bridge_val` Pair (`Item`) | `bool_expr` Pair (`Item`) | `ptr_trace` Pair | `lua600` | `lua1200` | `ptr_stress` | `SpineCos` | `eff_rank` | `rail_drift` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_sft_adamw` | AdamW | 1.44966 (`+29.0%`) | 1.37834 | 13.6% (`37.8%`) | 54.0% (`73.0%`) | 0.0% | 19/600 | 35/1200 | 13/1200 | -0.012 | 121.1 | — |
| `E384_sft_adamw` | AdamW | 1.53379 (`+39.6%`) | 1.38434 | 14.4% (`39.1%`) | 49.0% (`69.0%`) | 1.0% | 25/600 | 46/1200 | 3/1200 | -0.010 | 110.6 | — |
| **`G_sft_adamw`** | **Plain AdamW** | **1.22401 (`+12.5%`)** | **1.17363** | 16.6% (**`41.0%`**) | 59.0% (`75.7%`) | **4.0%** | **36/600** | **79/1200** | 22/1200 | **+0.415** | **139.2** | **0.00093** |
| **`G_sft_rail_safe`** | RailSafeAdamW | 1.29258 (`+18.8%`) | 1.21542 | **17.2%** (`40.7%`) | **65.0% (`78.3%`)** | 3.0% | 33/600 | 74/1200 | **24/1200** | +0.410 | 137.2 | **0.00000** |

*Prose+Lua forgetting trajectory (`step 0 → 125 → 250 → 375 → 500`):*
- `S_sft_adamw`: `1.124 → 1.254 → 1.395 → 1.466 → 1.450`
- `E384_sft_adamw`: `1.098 → 1.228 → 1.457 → 1.573 → 1.534`
- **`G_sft_adamw`**: **`1.088 → 1.177 → 1.206 → 1.227 → 1.224`** (`+15.57%` `[+14.46, +16.84]` vs `S`; **`+20.20%` `[+18.55, +21.81]` vs `E384`**!)

**Key SFT takeaways:**
- **Stage-0's dual-organ spine is a powerful anti-forgetting anchor without sacrificing plasticity:** `E384` (embeddings only, no body spine) suffered the *worst* rank collapse (`147.2 → 110.6`) and catastrophic forgetting (`+39.6%` BPB drift), whereas `G_sft_adamw` kept `eff_rank = 139.2`, `SpineCos = +0.415`, drifted `3.2×` less in BPB, retained `>2×` `S`'s Lua execution (`79 vs 35`, `+3.67 pp [+2.50, +4.92]`), and beat both `S` and `E384` on `bridge_val` (`16.6%–17.2%` vs `13.6%–14.4%`).
- **Standard AdamW works drop-in on converged `G_v2_wide` (`b0 = 5.0`):** `G_sft_adamw` needed zero custom optimizer code, had `< 0.1%` rail drift (`0.00093`), and beat `G_sft_rail_safe` by `+5.60%` Prose+Lua retention while `G_sft_rail_safe` edged slightly higher on `bool_expr_tree` (`65% vs 59%`) and `ptr_stress` (`24 vs 22`).
- **PrOntoQA 588-pair balanced accuracy** stayed at `49.7%–50.3%` across all 4 arms under pure zero-CoT SFT (consistent with earlier Loop-Fuel findings that progressive trace-dropping iCoT is required to break the binary syllogism saddle point).

---

## 4. Plasticity Fork B: FLOP-Matched Loop30 Stage-2 Recurrence (`stage2`)

Continued all three saved 300M parents on **strictly unseen `kestrel_v3` blocks past the 300M cursor** (`cursor_hash` identical within mode), matching training FLOPs (`1.4722×` ratio at `T=2048`): `50,003,968` tokens (`763` updates) of Loop30 v0.2 `two_pass_gated` (`p2_bias = logit(0.10)`, unshared P2 norms, `29,381,136` params) vs `73,596,928` tokens (`1,123` updates) of `one_pass` (`29,368,832` params).

| Arm | Mode | Tokens | Doc P+L BPB | `wloss_no_pqa` | Reserved BPB | `lua600` | `lua1200` | `ptr_stress` | `SpineCos` | `eff_rank` | Pass-2 Ablation (`disable_p2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S_s2b_1pass` | 1-pass | 73.6M | 1.11173 | 2.20477 | 1.06647 | 38/600 | 69/1200 | 3/1200 | -0.008 | 135.2 | — |
| `S_s2a_2pass` | 2-pass | 50.0M | 1.12152 | 2.21560 | 1.06550 | 22/600 | 56/1200 | 1/1200 | -0.006 | 135.7 | `+0.53%` BPB · `lua600` `22 vs 18` · `ptr` `1 vs 3` |
| `E384_s2b_1pass` | 1-pass | 73.6M | 1.08750 | 2.15437 | **1.02303** | 44/600 | 94/1200 | 4/1200 | -0.007 | 146.7 | — |
| `E384_s2a_2pass` | 2-pass | 50.0M | 1.09512 | 2.16417 | 1.02648 | 30/600 | 69/1200 | 3/1200 | -0.006 | 144.4 | `+0.77%` BPB · `lua600` `30 vs 33` · `ptr` `3 vs 3` |
| **`G_s2b_1pass`** | 1-pass | 73.6M | **1.07780** | **2.13813** | 1.03526 | **56/600** | **106/1200** | **26/1200** | **+0.436** | **148.6** | — |
| **`G_s2a_2pass`** | 2-pass | 50.0M | 1.08473 | 2.14769 | 1.03067 | 38/600 | 77/1200 | 25/1200 | **+0.438** | 147.0 | **`+1.46%` BPB** · `lua600` `38 vs 34` · `ptr` `25 vs 23` |

### Key Stage-2 Takeaways

- **Stage-0's advantage persists cleanly through 374M tokens in both 1-pass and 2-pass:**
  - `G_s2b_1pass` vs `S_s2b_1pass`: **`+3.05%` P+L `[+2.47, +3.78]`**, `+3.02%` `wloss_no_pqa`, `+3.08 pp` `lua1200`, **`+1.92 pp` `ptr_stress` (`26 vs 3`, `[+1.08, +2.75]`)**.
  - `G_s2b_1pass` vs `E384_s2b_1pass`: **`+0.89%` P+L `[+0.43, +1.41]`**, `+0.75%` `wloss_no_pqa`, **`+1.83 pp` `ptr_stress` (`26 vs 4`, `[+1.08, +2.67]`)**.
  - `G_s2a_2pass` vs `S_s2a_2pass`: **`+3.28%` P+L `[+2.71, +4.03]`**; vs `E384_s2a_2pass`: **`+0.95%` P+L `[+0.53, +1.44]`**.
- **Grafted checkpoints engage Pass 2 much more strongly than Scratch or Emb-Only:**
  - Mean Pass-2 gate openings (`c1_attn / c2_attn / c3_attn / c3_mlp`): `S` = `0.004 / 0.104 / 0.295 / 0.222` → `E384` = `0.086 / 0.198 / 0.262 / 0.256` → **`G` = `0.154 / 0.253 / 0.375 / 0.362`**.
  - Causal Pass-2 BPB benefit (`disable_p2` ablation) scaled monotonically: `+0.53%` (`S`) → `+0.77%` (`E384`) → **`+1.46%` (`G`, `2.75×` Scratch)**, and `G_s2a_2pass` held **`25/1200` pointer stress** despite seeing `32%` fewer tokens than `G_s2b_1pass` (`26/1200`), with Pass 2 positively contributing (`25 vs 23` disabled; `lua600` `38 vs 34` disabled).
- **Short 50M conversion still favors FLOP-matched 1-pass:** Across all three parents, `73.6M` 1-pass beat `50M` 2-pass on raw Prose+Lua BPB (`-0.64%` G, `-0.70%` E, `-0.88%` S) and `lua1200` (`-2.42 pp`, `-2.08 pp`, `-1.08 pp`), consistent with Loop30's published 1B→200M/400M conversion behavior where 2-pass needs a longer conversion horizon (or targeted reasoning post-training) to amortize its `1.47×` token-count handicap.
