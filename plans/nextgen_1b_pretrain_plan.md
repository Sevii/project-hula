# Next-Gen Small Model 1B Pre-Training Plan (`nextgen_1b_v1`)

**Version:** 1.0 — 29 December 2026  
**Scope:** Unified `100M` screen → `1B` fresh pretraining (`2B`-extensible from `800M` `ckpt_stable.pt`) for the next-generation `24M–38M` looping and loop-adjacent model family ([next_gen_20_40m_looping_concepts.md](../docs/model_concepts/next_gen_20_40m_looping_concepts.md)): `Chameleon-38M`, `Termite-35M`, `Weaver-29M`, `Nautilus-24M`, `Firefly-27M`, `Cuttlefish-31M`, `Portia-28M`, `Sidewinder-36M`, `Scorpion-32M`, `PistolShrimp-26M`, `Archerfish-33M`, and `Bombardier-30M`.  
**Target Hardware:** Single `NVIDIA GeForce RTX 5070 Ti` (`16 GB` VRAM, `≤ 12.0 GiB` peak reserved gate) with optional Modal H100/L40S overflow.

---

## 0. Motivation & Relationship to `mantis50_v1`

Keep `mantis50_v1` (`v3_1b`, manifest `2f623c4b`) frozen for all historical `Mantis-50M` (`Prime`, `Raptor`, `Hive`) and `Kestrel-50M` comparisons. The audited `1B` + `Path A` + `M5` results ([mantis50_1b_design_comparison.md](../docs/mantis50_1b_design_comparison.md)) and pretraining audit ([training_curriculum_v1_pretraining_addendum.md](training_curriculum_v1_pretraining_addendum.md)) exposed five concrete gaps in `mantis50_v1` that directly constrain the new generation:

1. **Raw `1B` rule-following blindness:** All three `50M` models solved `0/200` long rule pairs and `1–2/200` short pairs before Stage-2 `Path A`, driven by `C=9` receiving only `8%` of tokens (all during `1-sqrt` LR decay) and `loop_fuel` (`2.5%`) / `openfrontier` (`0%`) arriving largely after peak LR ended.
2. **Lua quality imbalance:** `lua_oss` was squeezed to `0.5%` (`5M` tokens at `1B`) by its `14.65M` cap while `9%` came from dialect-noisy `lua_starcoder` (Roblox Luau, WoW addons, Neovim configs, LuaJIT FFI), leaving `mbpp-lua` at `0–3/100`.
3. **Oversized `synth` (`7.5% / 7.0%`, `74M` at `1B`):** Larger than `science` (`6%`), `prontoqa` (`4.5%`), or `lua_exec` (`3.5%`), while schemas/tables/logs and verified state transitions were absent.
4. **Counterfactual reading & multi-token blind spots:** Only `7.0%` of stable tokens were paired twins—with **zero counterfactual reading/edited-fact pairs**, matching the `97–99%` edited-fact blindness on `A–E` reading—and `reasoning_w_answer = 6.0` heavily favored 1–2 token outputs over multi-token code synthesis.
5. **Cooldown shock & Stage-2 overlap:** Dumping `openfrontier` (`0% → 7%`) only in cooldown shocked the distribution, and pretraining `loop_fuel` overlapped the Stage-2 `Path A` `release_v1` pool (`88.3%` consumed by `2B`).

**Two-track discipline:**
- When screening a single new architecture strictly against saved `Mantis-50M` / `Kestrel-50M` checkpoints, run a matched `100M` check on frozen `mantis50_v1` (`2f623c4b`) with `--pretrain-v2` trainer hygiene.
- For the full **`nextgen_1b_v1`** generation (including a matched `Mantis-Turbo` / `Raptor` control arm), cut over cleanly to the locked tokenizer, ratio-adjusted `17`-domain shard pack, and `pretrain_v2` schedule specified below.

---

## 1. Pre-Flight Gate: 8K Tokenizer Refit

All 12 next-gen models train **from scratch** (zero checkpoint weight inheritance from `Prime`/`Raptor`), making this the one clean window to adopt the refitted `8,192`-vocab byte-level BPE ([mantis_tokenizer.md](../docs/mantis_tokenizer.md)):
- **Estimated token savings at `0` extra parameters:** `-4.96%` overall, `-29.7%` on PrOntoQA pairs, `-11.7%` on Loop Fuel, `-7.1%` on FineMath, `-3.6%` on Lua execution (single ASCII digits remain isolated; `eos_id = 1`).
- **Go/No-Go Gate before packing `shards_8k_nextgen_v1/`:** Run the matched `100M` tokenizer pilot (`current 8K` vs. `refitted 8K` via [build_mantis_tokenizer_v2.py](../scripts/build_mantis_tokenizer_v2.py) and [mantis_raptor_tokenizer_v2_build.yaml](../queues/mantis_raptor_tokenizer_v2_build.yaml)), scoring **bits per UTF-8 byte**, renamed-rule transfer, and paired Lua after identical Path A supervision. Freeze the winning `8,192`-vocab tokenizer (`SHA-256` pinned in `MANIFEST.json`) for every next-gen run.

---

## 2. Data Mix: `nextgen_1b_v1` (Stable `0–80%` → Cooldown `80–100%`)

Exact sums: **`100.00%` stable / `100.00%` cooldown** (`1,000.0M` scheduled positions at `1B`; `2,000.0M` if extended from `ckpt_stable.pt` to `2B`). Keep domain declaration order fixed so per-domain shuffle seeds remain deterministic.

| # | Domain | Pack Mode & Roles | `mantis50_v1` (S / C %) | **`nextgen_1b_v1` (S / C %)** | `1B` Tok (M) | `Δ` vs `v1` (M) | `1B` Rows (`T=2048`) | `2B` Tok (M) | `1B` Easy Split (`0–200M`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`prose_dclm`** | `stream` | `20.0 / 12.0` | **`19.0 / 11.5`** | `175.0` | `-9.0` | `85,449` | `350.0` | — |
| 2 | **`prose`** | `stream` | `12.0 / 8.0` | **`11.0 / 7.5`** | `103.0` | `-9.0` | `50,293` | `206.0` | — |
| 3 | **`finemath`** | `stream` | `18.0 / 20.0` | **`17.5 / 19.5`** | `179.0` | `-5.0` | `87,402` | `358.0` | — |
| 4 | **`science`** | `stream` | `6.0 / 4.0` | **`5.5 / 3.5`** | `51.0` | `-5.0` | `24,902` | `102.0` | — |
| 5 | **`code`** | `stream` | `14.0 / 9.0` | **`12.5 / 8.5`** | `117.0` | `-13.0` | `57,129` | `234.0` | — |
| 6 | **`lua_starcoder_clean`** | `stream` (dialect-filtered) | `9.0 / 7.5` | **`6.5 / 5.0`** | `62.0` | `-25.0` | `30,273` | `124.0` | — |
| 7 | **`lua_oss`** | `stream` (expanded Lua 5.4) | `0.5 / 0.5` | **`2.5 / 2.5`** | `25.0` | `+20.0` | `12,207` | `50.0` | — |
| 8 | **`lua_func_tests`** *(NEW)* | `binpack + roles` | `0.0 / 0.0` | **`1.0 / 1.5`** | `11.0` | `+11.0` | `5,371` | `22.0` | — |
| 9 | **`prontoqa`** | `paired binpack + roles` | `4.5 / 5.0` | **`5.0 / 5.5`** | `51.0` | `+5.0` | `24,902` | `102.0` | `10.0M` |
| 10 | **`lua_exec`** | `binpack + roles` | `3.5 / 4.5` | **`3.5 / 4.5`** | `37.0` | `0.0` | `18,066` | `74.0` | `7.0M` |
| 11 | **`lua_exec_pairs`** | `paired binpack + roles` | `2.5 / 3.5` | **`3.0 / 4.0`** | `32.0` | `+5.0` | `15,625` | `64.0` | `6.0M` |
| 12 | **`reading_twins`** *(NEW)* | `paired binpack + roles` | `0.0 / 0.0` | **`1.5 / 2.0`** | `16.0` | `+16.0` | `7,812` | `32.0` | `3.0M` |
| 13 | **`synth`** | `binpack + roles` | `7.5 / 7.0` | **`3.5 / 2.5`** | `33.0` | `-41.0` | `16,113` | `66.0` | — |
| 14 | **`schema_tables_logs`** *(NEW)* | `binpack + roles` | `0.0 / 0.0` | **`1.5 / 1.5`** | `15.0` | `+15.0` | `7,324` | `30.0` | — |
| 15 | **`state_transitions`** *(NEW)* | `binpack + roles` | `0.0 / 0.0` | **`1.5 / 1.5`** | `15.0` | `+15.0` | `7,324` | `30.0` | — |
| 16 | **`loop_fuel_pretrain`** | `binpack + roles` (disjoint) | `2.5 / 12.0` | **`4.0 / 15.5`** | `63.0` | `+19.0` | `30,762` | `126.0` | — |
| 17 | **`openfrontier`** | `binpack + roles` | `0.0 / 7.0` | **`1.0 / 3.5`** | `15.0` | `+1.0` | `7,324` | `30.0` | — |
| | **Total** | | **`100.0 / 100.0`** | **`100.0 / 100.0`** | **`1,000.0`** | **`0.0`** | **`488,278`** | **`2,000.0`** | **`26.0M`** |

### 2.1 Category Rollup (`mantis50_v1` → `nextgen_1b_v1`)

| Category | `mantis50_v1` (S / C %) | `nextgen_1b_v1` (S / C %) | `1B` Tok (M) | Rationale |
|---|---:|---:|---:|---|
| **General Prose** | `32.0 / 20.0` | **`30.0 / 19.0`** | `278.0` (`-18M`) | Preserves language fluency and calibration. |
| **Math & Science** | `24.0 / 24.0` | **`23.0 / 23.0`** | `230.0` (`-10M`) | Keeps strong FineMath core (`179M`). |
| **Code & Clean Lua 5.4** | `23.5 / 17.0` | **`22.5 / 17.5`** | `215.0` (`-7M`) | Replaces `25M` dialect-noisy StarCoder Lua with `+20M` clean `lua_oss` and `+11M` WASM-verified `lua_func_tests`. |
| **Counterfactual Twins** | `7.0 / 8.5` | **`9.5 / 11.5`** | `99.0` (`+26M`) | Adds `reading_twins` (`16M`) + boosts `prontoqa`/`lua_exec_pairs` so Twin A/B sit in lockstep microbatches. |
| **Structured & State** | `11.0 / 11.5` | **`10.0 / 10.0`** | `100.0` (`-11M`) | Shifts `-41M` out of `synth` into `schema_tables_logs` (`15M`) and `state_transitions` (`15M`). |
| **Reasoning Traces** | `2.5 / 19.0` | **`5.0 / 19.0`** | `78.0` (`+20M`) | Raises peak-LR `loop_fuel_pretrain` (`2.5% → 4.0%`, disjoint from Path A) and smooths `openfrontier` (`1.0% → 3.5%`, single-pass at `2B`). |

### 2.2 Role Loss Weights & Document Masking

- **Masking:** `intra_doc_mask = True` (`CompiledFlexAttention` / `flex_attention`) and **`mask_all_eos_transitions = True`** across all `17` domains (eliminates the `828,612` scored cross-document `<|eos|>` transitions on continuous streams).
- **Four role-weight tiers** (`0=pad, 1=prompt, 2=answer, 3=eos`):

| Tier | Domains | `w_prompt` | `w_answer` | `w_eos` |
|---|---|---:|---:|---:|
| **Plain streams** | `prose_dclm`, `prose`, `finemath`, `science`, `code`, `lua_starcoder_clean`, `lua_oss` | `1.00` | `1.00` | `1.00` |
| **Short-answer & paired reasoning** | `prontoqa`, `lua_exec`, `lua_exec_pairs`, `reading_twins`, `synth`, `state_transitions` | `0.25` | `5.00` | `1.00` |
| **Multi-token code & schemas** | `lua_func_tests`, `schema_tables_logs` | `0.35` | `2.00` | `1.00` |
| **Compact traces** | `loop_fuel_pretrain`, `openfrontier` | `0.25` | `1.50` | `1.00` |

---

## 3. Exact 1B Training Schedule (`1,000,013,824` Positions · `19,837` Updates)

Inherits the verified batch-ramp and WSD continuation contract from [models/mantis50/data.py](../models/mantis50/data.py), [models/mantis50/training.py](../models/mantis50/training.py), and [plans/kestrel50_2b_plan.md](kestrel50_2b_plan.md) so every fresh `1B` run saves a clean **`ckpt_stable.pt` at `800M`** that extends seamlessly to `2.0B` (`+1.2B` tokens, zero cooldown shock, zero repeated rows).

### 3.1 Token Milestones & Optimization Dynamics

| Horizon | Update Step | Batch Size (`T=2048`) | LR & Optimizer (`MuonAdamW`) | Progressive Depth (`D_s / D_m / D_d`) | Curriculum & Checkpoints |
|---|---:|---:|---|---|---|
| `0 → 30M` (`3%`) | `1 → 915` | `32,768` (`16` seqs) | Linear warmup `0 → peak` · MoE `balance_eta = 5e-3` (zero-centered) | `100% D_s` | `train_easy` active on `{prontoqa, lua_exec, lua_exec_pairs, reading_twins}` |
| `30M → 100M` | `916 → 3,051` | `32,768` | Peak LR (`adam=4e-4`, `muon=3e-3`, `core_lr_mult=0.7`) · `balance_eta: 5e-3 → 1e-3` | `100% D_s` | `train_easy` active |
| `200M` (`20%`) | `6,103` | `32,768` | Peak LR · `balance_eta = 1e-3` | `100% D_s` | Switch all `EASY_DOMAINS` from `train_easy` → full `train` |
| `300M` (`30%`) | `9,156` | **`65,536`** (`32` seqs) | Peak LR (exact ramp at `300,023,808` tok) | `100% D_s` | Full global batch (`micro_batch_size ∈ {2, 4}`) |
| **`400M` (`40%`)** | **`10,681`** | `65,536` | Peak LR | **`50% D_s / 50% D_m`** | Save **`ckpt_pre_growth.pt`** (clean WSD branch point) + full val |
| **`650M` (`65%`)** | **`14,496`** | `65,536` | Peak LR | **`25% D_s / 45% D_m / 30% D_d`** | Eliminates `D_s → D_d` jump + full val |
| **`800M` (`80%`)** | **`16,785`** | `65,536` | Begin `1-sqrt` WSD decay (`1.0× → 0.01×`) · Start horizon EMA **`0.99727`** (`12%` of `3,051` cooldown steps) | **`30% D_s / 40% D_m / 30% D_d`** | Save **`ckpt_stable.pt`** (`2B` branch point) · Switch to cooldown mix + full val |
| `900M → 1,000M` | `18,311 → 19,837` | `65,536` | `1-sqrt` tail · `balance_eta: 1e-3 → 0` linearly | `30% D_s / 40% D_m / 30% D_d` | Save periodic ckpts every `1,000` steps |
| **`1,000,013,824`** | **`19,837`** | `65,536` | `0.01×` peak LR · `balance_eta = 0` | Final | Save **`ckpt_final.pt`** + **`ckpt_final_ema.pt`** + full val & kill-switches |

- **Aggregate depth exposure (`1B`):** **`62.25% D_s / 27.25% D_m / 10.50% D_d`** (more than triples default-eval `D_m` exposure at peak LR vs. `mantis50_v1`'s `8%` cooldown-only).
- **Optimizer defaults:** `MuonAdamW` (`adam_betas=(0.9, 0.95)`, `adam_wd=0.1`, `muon_wd=0.05`, `grad_clip=1.0`, `z_loss_coeff=1e-4`, `zero_center_balance_bias=True`, `retry_nonfinite=True`). Remember [shared/muon.py](../shared/muon.py) accepts strictly `2D` and `3D` tensors; never route `1D`, `4D`, embeddings, routers, or `≤ 64`-rank controller heads to Muon.
- **`100M` screen mirror (`stage="pilot"`):** Exact `0.1×` horizon (`100,007,936` tok, `1,984` updates, `warmup=3M`, `easy_end=20M`, `ramp=30M`, `pre_growth=40M`, `growth=65M`, `stable_end=80M`, `cd_steps=305`, horizon EMA `0.97268`), paired with a **`2,000`-step mini-Path A** so multi-hop learners separate cleanly before committing `1B` compute.

---

## 4. Architecture-Specific Binding Matrix (Wave 1 → Wave 4)

Every architecture uses the identical `nextgen_1b_v1` loader, seed (`1729`), token milestones, and validation cohorts, binding its own native depth triple `(D_s, D_m, D_d)`, RTX 5070 Ti microbatch/checkpointing profile (`≤ 12.0 GiB` reserved), and required pre-build fixes:

| Wave | Model (`arch`) | Depth Triple `(D_s, D_m, D_d)` | RTX 5070 Ti `B_micro` & Ckpt | Mandatory Pre-Training Fix / Schedule Hook |
|---:|---|---|---|---|
| **1** | **`Chameleon-38M`** (`chameleon38`) | `L = (6, 9, 12)` *(OOD eval `16, 24`)* | `mb=4`, `--ckpt-c12-only` | Share 1 norm set (or `1 + 0.5*tanh` delta) instead of signed Chebyshev norm mixing; equal-std init across `k=0..5`; `1e-3` basis-orthogonality reg on `W_down`; `A_cheb` in AdamW no-decay (`lr×0.5`); pre-materialize fixed-`L` weights for `B=1` decode. |
| **1** | **`Termite-35M`** (`termite35`) | `R_ticks = (6, 8, 10)` | `mb=2` *(or `mb=4` w/ `ckpt >= 8`)* | Wire `g_self`, `Q_sense_norm`, `w_cell`, and `apply_partial_rope_single` on `q_perim`; store Odd/Even FFNs as separate 3D `[16, ...]` tensors for `Muon`; `0` MoE load balancer needed. |
| **1** | **`Weaver-29M`** (`weaver29`) | `C = (6, 9, 12)` *(OOD eval `20, 28`)* | `mb=4`, `--ckpt-c12-only` | Cache `(k_c, v_c)` once per emitted tape step; init `fsq_scale=1.0, fsq_shift=0.0`; omit `W_ctc_bridge` during pretraining (attach optionally in Stage-2 Path A). |
| **1** | **`Nautilus-24M`** (`nautilus24`) | `R_burrow = (8, 12, 16)` | `mb=2` *(or `mb=4` w/ `ckpt >= 12`)* | Anneal pushdown op temp `tau: 1.0 → 0.25` linearly over `0 → 800M` (frozen `0.25` + STE in cooldown, saved in checkpoint state); track/normalize chamber occupancy; PyTorch `F.grouped_mm` (`d_expert=240`). |
| **2** | **`Firefly-27M`** (`firefly27`) | `C = (6, 9, 12)` *(OOD eval `24, 30`)* | `mb=2` *(4-lane FFN)* or `mb=4` *(collapsed)* | Fix explicit Gear A ↔ Kuramoto ordering; log Kuramoto order parameter `R_sync_coh` on val cohorts; `G_lane` in AdamW no-decay. |
| **2** | **`Cuttlefish-31M`** (`cuttlefish31`) | `C = (6, 9, 12)` | `mb=2` + mandatory Gear B grad ckpt | Non-zero `N(0, 0.02)` init on `(u,v)` rows of `W_comp_up` (prevents step-0 dead grad); use damped Householder `M ← M(I - 2β vvᵀ)` (`||M||_op ≤ 1`). |
| **2** | **`Scorpion-32M`** (`scorpion32`) | `C = (6, 9, 12)` | `mb=2` or `mb=4` w/ `--ckpt-c12-only` | Supervise `conflict_logit` BCE on all `role == 2` answer tokens during pretraining (prevents dead `W_conf`); restrict manual `Attn_neg` edit-span loss strictly to answer query rows on twin domains. |
| **3** | **`Portia-28M`** (`portia28`) | `C = (4, 6, 8)` (`W=8` canvas) | `mb=4`, `--ckpt-c8-only` | Random phase `u ∈ {0..7}` on plain streams; **pin anchor `a_m` to exact `role == 2` start** on binpack reasoning/twin domains; mask loss & `canvas_mask` wherever `doc_ids[a_m+1+w] != doc_ids[a_m]`. |
| **3** | **`Sidewinder-36M`** (`sidewinder36`) | Fixed `S = 4` stages (`R = 8`) | `mb=4` | Replace `E=32` MoE core with dense/FiLM core so `M=4` wavefront actually amortizes `B=1` HBM reads; joint `0.75 CE(z_4) + 0.15 CE(z_1) + 0.10 KL` loss throughout. |
| **3** | **`PistolShrimp-26M`** (`pistolshrimp26`) | `R_piston = (8, 12, 16)` | `mb=4` | Detach `P_prev` across `256`-tok chunks during pretraining; use `.role.bin` prompt-end trigger on structured/twin domains; add 2-layer Stage-3 decoder or Stage-1 auxiliary LM loss. |
| **4** | **`Archerfish-33M`** (`archerfish33`) | `R = (4, 6, 8)` (`P=8` particles) | `mb=1` + heavy ckpt | Replace broken `rank_bias_4x8` with sequential soft-masking or STE top-4; custom `8T × T` causal attention mask; gate `8×` WTA logits on `N_act ≤ 2048`. |
| **4** | **`Bombardier-30M`** (`bombardier30`) | `R_warm=2`, `R_grad = (4, 6, 8)` | `mb=1`, `N_sup ≤ 512` | Move energy descent post-Coda (or switch to correctness-conditioned verifier); truncate `create_graph=True` to final `1–2` steps to clear `12.0 GiB` VRAM gate. |

---

## 5. Shard Pack Prerequisites & Single-Pass `2B` Headroom

Target physical pool capacities for `shards_8k_nextgen_v1/` so every pool stays **`< 92%` utilized** across both `1B` and any `800M → 2B` extension:

| Pool | `1B` Allocation | `2B` Allocation | Required Pool Capacity | Build / Upgrade Path |
|---|---:|---:|---:|---|
| `prose_dclm`, `prose`, `finemath`, `science`, `code` | `625M` | `1,250M` | Existing pools abundant | Repack under locked `nextgen_1b_v1` tokenizer (if refitted) with `mask_all_eos_transitions`. |
| **`lua_starcoder_clean`** | `62M` | `124M` | `≥ 140M` | Filter raw StarCoder Lua via [prepare_pretrain_v2_data.py](../scripts/prepare_pretrain_v2_data.py) (`audit_lua_54_jsonl`, stripping Luau/WoW/Neovim/LuaJIT FFI). |
| **`lua_oss`** | `25M` | `50M` | `≥ 55M` | Expand [build_lua_corpus.py](../data_build/build_lua_corpus.py) by `+40M` clean permissive MIT/Apache-2.0 Lua 5.4 repos (deduplicated against `holdout_native` & eval). |
| **`lua_func_tests`** *(NEW)* | `11M` | `22M` | `≥ 25M` | Curated WASM-verified functions from `data/ling_lua_audit/` + procedural `hula-synth` functions with `assert(...)` unit tests (`0` overlap with `mbpp-lua`). |
| **`reading_twins`** *(NEW)* | `16M` (`3M` easy) | `32M` (`6M` easy) | `≥ 36M` (`≥ 7M` easy) | Procedural paired counterfactual reading passages (`1–4` paragraphs, single decisive fact edit, both direct value and rotated `A–E` options; disjoint from eval/choices). |
| **`schema_tables_logs`** *(NEW)* | `15M` | `30M` | `≥ 34M` | Varied SQL/JSON schemas, CSV/Markdown tables, structured logs with verified lookup/filter/aggregate answers (disjoint from `context` eval). |
| **`state_transitions`** *(NEW)* | `15M` | `30M` | `≥ 34M` | Verified variable swaps, nested boolean/scope stacks, pointer chains, and DFS backtrack transitions (directly exercises `Nautilus`, `Cuttlefish`, `Termite`). |
| **`loop_fuel_pretrain`** | `63M` | `126M` | `≥ 140M` | Fresh procedural `10`-family seeds verified hash-disjoint from Stage-2 `Path A` `release_v1` via [prepare_pretrain_v2_data.py](../scripts/prepare_pretrain_v2_data.py). |
| **`prontoqa` / `lua_exec` / `lua_exec_pairs`** | `51M / 37M / 32M` | `102M / 74M / 64M` | `≥ 112M / 82M / 72M` | Existing v3 pools cover `1B` cleanly; top up `prontoqa` (`+25M` + `train_easy +6M`) and `lua_exec_pairs` (`+20M` + `train_easy +6M`) for `2B` headroom. |
| **`openfrontier`** | `15M` | `30M` | `≥ 33M` | Fits single-pass inside `OpenFrontier-10K` (`30–50M` raw tokens). |

**Release Audit (`budget_plan` + `MANIFEST.json`):** Before launching any GPU job, run a full CPU loader replay (`budget_plan` + zero val overlap + `SHA-256` manifest digest) confirming exact quota alignment across `100M`, `1B`, and `2B` horizons, even pair counts on all three paired domains (`prontoqa`, `lua_exec_pairs`, `reading_twins`), and zero overlap against `data/eval/` and Stage-2 `release_v1`.

---

## 6. Validation, Telemetry & Promotion Gates

### 6.1 Immutable Validation & Mechanism Diagnostics
- **Validation cohort:** `48` distinct held-out rows per domain across `16` domains (`openfrontier` tracked separately at `weight = 0.0` in aggregate `val_loss` so aggregate loss remains comparable across ablations).
- **Full validation milestones:** `400M`, `650M`, `800M`, and `1,000M` (raw + EMA). Every full validation evaluates `(0, D_s, D_m, D_d)`, logs `val_gain_mid_to_deep`, and runs mechanism/routing diagnostics on four fixed cohorts: **`prose_dclm`**, **`lua_exec`**, **`prontoqa`**, and **`reading_twins`** (tracking counterfactual flip rate during pretraining).
- **Automatic kill-switches on `ckpt_final_ema.pt`:** Run each architecture's zero-training causal intervention (`freeze_tau_mid`, `sever_channels`/`zero_dark_cells`, `continuous_bypass`, `flat_register`, etc.) before promoting to Stage 2.

### 6.2 Stage-by-Stage Promotion Criteria

1. **CPU & GPU Preflight Gate (`scripts/check_<arch>.py` + `bench.py`):**
   - Exact parameter count & disjoint `MuonAdamW` `param_groups()` (zero 1D/4D/router leaks into Muon).
   - Non-zero, finite step-0 gradients on every trainable parameter.
   - Strict causality, intra-doc masking, asymmetric `R=0` prefill cache parity, and `≤ 12.0 GiB` peak reserved VRAM over `20` max-depth updates at `65,536` tok/update.
2. **`100M` Screen + `2,000`-step Mini-Path A (`~40 min` desktop / `~20 min` H100):**
   - `0` dead experts after step `30` (`rel_load_max < 4.0` for MoE models).
   - Kill-switch confirms causal reliance on the new mechanism.
   - Beats the matched `100M` `Mantis-Turbo` / `Raptor` `nextgen_1b_v1` control by **`≥ +3.0 pp`** on its target paired suite (`4–5 hop` rules, `600` paired `lua_exec`, `reading_twins`, or Maze backtracks) **or** achieves **`≥ 1.5×` measured `B=1` decode speedup** at preserved paired accuracy.
3. **Fresh `1B` (`ckpt_stable.pt` saved at `800M`) → Full `10,000`-step Disjoint `Path A` + `hula-bench`:**
   - Compare on `PrOntoQA` `1–3h` & `4–5h` complete pairs, `600` paired `lua_exec`, `math_lua_v1` (`mbpp-lua`, `gsm8k`, `BBH`), `reading_twins` dev, and `B=1` decode latency.
   - Pull the trigger on **`ckpt_stable.pt` (`800M`) → `2B`** only for models beating `Raptor` (`194/200` short, `81/200` long) or `Prime` (`293/600` Lua) or establishing a strictly better speed–accuracy Pareto frontier.

---

## 7. Implementation Checklist

- [ ] Run the matched `100M` 8K tokenizer refit pilot ([mantis_raptor_tokenizer_v2_build.yaml](../queues/mantis_raptor_tokenizer_v2_build.yaml)) on `popos` and lock the `nextgen_1b_v1` tokenizer hash.
- [x] Build generators, WASM Lua 5.4 batch verifier, and decontamination hooks for the four new pools ([reading_twins.py](../scripts/nextgen_data/reading_twins.py), [schema_tables_logs.py](../scripts/nextgen_data/schema_tables_logs.py), [state_transitions.py](../scripts/nextgen_data/state_transitions.py), [lua_func_tests.py](../scripts/nextgen_data/lua_func_tests.py)) and end-to-end packer/SHA-256 `MANIFEST.json` builder ([prepare_nextgen_data.py](../scripts/prepare_nextgen_data.py), [nextgen_1b_v1_data_build.yaml](../queues/nextgen_1b_v1_data_build.yaml)).
- [x] Implement `nextgen_1b_v1` recipe (`--data-recipe nextgen_1b_v1`), 4-tier role weighting, `reading_twins` routing telemetry, and CPU audit replay ([nextgen_data.py](../models/mantis50/nextgen_data.py), [data.py](../models/mantis50/data.py), [audit_kestrel_pretrain.py](../scripts/audit_kestrel_pretrain.py)), verified end-to-end in [test_nextgen_data.py](../tests/test_nextgen_data.py).
- [x] Patch Wave-1 specs in [next_gen_20_40m_looping_concepts.md](../docs/model_concepts/next_gen_20_40m_looping_concepts.md), implement all four Wave-1 architectures (`Chameleon-38M`, `Termite-35M`, `Weaver-29M`, `Nautilus-24M`) through CPU gates & unit tests, and add matched `100M` pilot batch ([nextgen_1b_v1_wave1_pilots.yaml](../queues/nextgen_1b_v1_wave1_pilots.yaml)).
- [x] On `popos`: built and audited `~/Projects/hula_shards/shards_8k_nextgen_v1/` (`MANIFEST.json` SHA-256 `97093144932edf69b9050c823ce53a6c81234c9a3062b0f2e51eee80fdc10b17`, `166` regular files, zero symlinks), including dialect-clean `lua_starcoder_clean` (`160M`), expanded `lua_oss` (`60M`), Stage-2-disjoint `loop_fuel_pretrain_2048` (`181.4M`), and all 4 new procedural/WASM-verified pools. Verified single-pass replay & zero train/val overlap across `100M`, `1B`, and `2B` ([nextgen_1b_v1_audit_pilot.json](../docs/audits/nextgen_1b_v1_audit_pilot.json), [nextgen_1b_v1_audit_1b.json](../docs/audits/nextgen_1b_v1_audit_1b.json), [nextgen_1b_v1_audit_2b.json](../docs/audits/nextgen_1b_v1_audit_2b.json)).
- [ ] On `popos`: run Wave-1 GPU preflights (`queues/{chameleon38,termite35,weaver29,nautilus24}_preflight.yaml`) and submit [nextgen_1b_v1_wave1_pilots.yaml](../queues/nextgen_1b_v1_wave1_pilots.yaml).
