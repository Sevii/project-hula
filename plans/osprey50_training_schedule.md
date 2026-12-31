# Osprey-50M Training Schedule & Execution Plan

**Version:** 1.0 — 31 December 2026  
**Architecture:** [`models/osprey50/`](../models/osprey50/) (`50,068,592` stored parameters; exact Mantis-Raptor parameter layout; 1,024-position local causal sliding windows across Prelude + 4 untied Sync blocks; 32,768-position global KV latch with separate 32-dim FP32 RoPE at base `1,000,000`; native CUDA ROLM router for eligible `<work>` decode steps).  
**Design Spec:** [`docs/model_concepts/osprey50_concept.md`](../docs/model_concepts/osprey50_concept.md)  
**Target Hardware:** Single `NVIDIA GeForce RTX 5070 Ti` (`16 GB` VRAM; preflight ceiling `<= 12.0 GiB` reserved and `>= 2.0 GiB` free over 20 worst-case `C=12` updates per length tier).

---

## 0. Tokenizer, Control-ID & Loss Contract

Every Osprey-50M training and evaluation artifact binds the frozen `8,192`-vocab Hula BPE tokenizer (`data/lua_sft/tokenizer.json`) and records `tokenizer_sha256` and `control_tokens` in `manifest.json` and every checkpoint:

| ID | Token | Role in Osprey-50M |
|---:|---|---|
| `0` | `<\|bos\|>` | Document start (always inside 128-token ROLM header) |
| `1` | `<\|eos\|>` | End of completion; cross-document `<\|eos\|> -> next` transitions masked |
| `2` | `<\|pad\|>` | Right-padding inside packed rows (isolated `doc_id`, weight `0.0`) |
| `3` | `<\|rsv0\|>` (`REASON`) | Supplied prompt suffix triggering `<work>` + `<answer>` generation |
| `4` | `<\|rsv1\|>` (`DIRECT`) | Supplied prompt suffix triggering direct `<answer>` generation |
| `5` | `<\|rsv2\|>` (`OPEN`) | Opening work marker (predicted with exact attention; enables ROLM after consumption) |
| `6` | `<\|rsv3\|>` (`CLOSE`) | Closing work marker (switches decoding back to exact attention upon consumption) |
| `7` | `<\|rsv4\|>` (`ANSWER`) | Opening final-answer marker (exact attention through `EOS`) |

**Per-example loss normalization (preserved across gradient accumulation):**
- **Reasoning (`work`):** prompt targets masked (`0.0`); `OPEN..CLOSE` weights sum to **`0.5`**; `ANSWER..EOS` weights sum to **`0.5`** (total `1.0` per example).
- **Direct (`direct`):** prompt targets masked (`0.0`); `ANSWER..EOS` weights sum to **`1.0`**.
- **Replay (`replay`):** valid within-document non-PAD targets normalized to **`1.0`** per row so general text/code replay cannot drown out short-answer supervision.
- **Query compaction & tiling:** only positions `i` with positive target weight at `i+1` enter the recurrent core (retaining original row positions for global RoPE and `same_doc(i, j) & j <= i`), tiled in chunks of `256` (fixed `Q_LEN=256` for zero-recompile FlexAttention) with tiled vocabulary cross-entropy and Z-loss (`1e-4`).

---

## 1. Phase-by-Phase Execution Roadmap

```mermaid
flowchart LR
    P0["Phase 0 (CPU)<br/>Build & Audit Datasets<br/>osprey_packed_v1"] --> P1["Phase 1 (GPU)<br/>16 GB Preflight Gate<br/>CUDA ROLM + 20x C12"]
    P1 --> P2["Phase 2 (GPU)<br/>8K Adaptation Pilot<br/>1,526 updates / 100M pos"]
    P2 --> P3["Phase 3 (GPU)<br/>8K Pilot Decision Gate<br/>200 dev worlds/family"]
    P3 -->|Pass >= +5 pp triples| P4["Phase 4 (GPU)<br/>From-Scratch 1B 32K Ladder<br/>15,259 updates / 1.000B pos"]
    P3 -->|Optional fast extension| P4B["Phase 4B (GPU)<br/>Donor-Adapted 32K<br/>3,815 updates / 250M pos"]
    P4 --> P5["Phase 5 (GPU)<br/>32K Promotion Eval<br/>1,000 unseen worlds/len"]
    P4B --> P5
```

---

## 2. Phase 0 — Dataset Build & Decontamination (`osprey_packed_v1`)

Build strictly split-disjoint worlds across all four grounded families (`shipment_join`, `pointer_path`, `ledger_correction`, `lua_state_trace`) with independent variation of evidence distance (`early`, `middle`, `late`, `spread`, `near`, `long_prompt_short_trace`) and chain depth (`2–6` steps). Every `(base, edit, control)` counterfactual triple and `(work, direct)` pair of a world shares one `world_id`, stays in the same split, and lands together within the same training update.

| Dataset Profile | Queue Manifest | Length Tiers | Grounded Rows / Tier | Eval Dev / Test Worlds |
|---|---|---|---|---|
| **`pilot_8k`** | [`queues/osprey50_data_pilot_8k.yaml`](../queues/osprey50_data_pilot_8k.yaml) | `2048, 4096, 8192` | `8,000 / 4,200 / 4,200` paired work+direct + replay | `800` dev (`200`/fam) · `1,000` test per tier |
| **`scratch_32k`** | [`queues/osprey50_scratch_32k.yaml`](../queues/osprey50_scratch_32k.yaml) | `2048, 8192, 16384, 32768` | `56k / 8k / 4.2k / 2.2k` paired + `280k` 2K replay | `800` dev (`200`/fam) · `1,000` test per tier |

Verify `cross_split_world_overlap == 0` in `manifest.json` before launching any GPU job.

---

## 3. Phase 1 — 16 GB GPU Preflight & Kernel Gate

**Queue:** [`queues/osprey50_preflight.yaml`](../queues/osprey50_preflight.yaml)  
**Command:** `python -m models.osprey50.preflight --lengths 2048,4096,8192,16384,32768 --updates 20 --output runs/osprey50/preflight_v1.json`

Mandatory gates before training:
1. Exact parameter count `50,068,592` and disjoint `MuonAdamW` param groups.
2. Native CUDA ROLM (`osprey_rolm_refresh`, `osprey_rolm_route`) parity vs FP32 reference at `(B=1, T=2051/8192/32768)` and `(B=4, T=8192)` with exact winning-chunk agreement and `261 KiB` B=1 summary footprint.
3. Packed-document isolation under both dense masks and compiled `FlexAttention`.
4. Bounded ring-buffer cache parity across `local_window=1,024` rollover (`T=1,280`) and exact `37.0 MiB` (`38,797,312` bytes) persistent BF16 KV at `T=32,768`.
5. **20 full worst-case updates at `C=12`** (including optimizer state, EMA, recomputation, and maximum supervised span) at each length tier, enforcing **`<= 12.0 GiB` peak reserved** and **`>= 2.0 GiB` free VRAM**. If a tier misses, automatically step down `query_tile_size` (`256 -> 128 -> 64`) with full front-end/burrow/tile checkpointing and record `max_passing_length`.

---

## 4. Phase 2 — First Experiment: 8K Adaptation Pilot (`pilot_8k`)

**Queue:** [`queues/osprey50_pilot_8k.yaml`](../queues/osprey50_pilot_8k.yaml)  
**Donor:** Raw 1B `Mantis-Raptor` EMA shadow weights from `runs/mantis_raptor/mantis_raptor_continue_1b_l40s_v1/ckpt_final.pt` (`ema_state["shadow"]` extracted automatically by `load_raptor_donor(..., prefer_ema=True)`; optimizer and step counters reset; donor SHA-256 recorded in manifest and provenance).  
**Total Budget:** **`1,526` updates** × `65,536` scheduled positions = **`100,007,936` scheduled positions** (~100M).

### 4.1 Stage Schedule (`pilot_8k`)

| Stage | Updates (1-indexed) | Seq Len | `mb × accum` | Work / Ans Caps | Max Prompt | Cycle Sampling | Data Mix (`work / direct / replay`) | Memory Checkpointing (`fe / burrow / tile`) |
|---|---:|---:|---|---:|---:|---|---|---|
| **`2k`** | `1 – 382` (`382`) | `2,048` | `4 × 8` | `256 / 64` | `1,724` | `C=6` (`100%`) | `60% / 20% / 20%` | `off / off / off` (`tile=256`) |
| **`4k`** | `383 – 763` (`381`) | `4,096` | `2 × 8` | `512 / 128` | `3,452` | `C=9` (`100%`) | `60% / 20% / 20%` | `off / on / off` (`tile=256`) |
| **`8k`** | `764 – 1,526` (`763`) | `8,192` | `1 × 8` | `512 / 128` | `7,548` | `C=6/9/12` (`0.2/0.3/0.5`) | `60% / 20% / 20%` | `on / on / on` (`tile=256`) |

### 4.2 Optimization & Checkpoints (`pilot_8k`)

- **Optimizer:** `MuonAdamW` (`adam_betas=(0.9, 0.95)`, `adam_wd=0.1`, `muon_wd=0.05`, `core_lr_mult=0.7`, `grad_clip=1.0`, `seed=1729`).
- **Peak LRs (quarter of Raptor peaks):** `AdamW = 1.0e-4`, `Muon = 7.5e-4`.
- **LR Curve:** linear warmup updates `1..75` → constant hold `76..1,220` → linear decay `1,221..1,526` to `0.1×` peak (`1.0e-5` / `7.5e-5`).
- **Router Balancing:** `load_balance_eta = 1e-3` (zero-centered in both Gear A and Gear B banks, applied once per optimizer step on active supervised assignments only), decaying linearly to `0` across the final `10%` (`1,374..1,526`).
- **EMA:** starts at cooldown (`update > 1,220`) with `decay = 0.995`.
- **Checkpoints & Transition Audits:** `ckpt_stage_2k.pt` (`382`), `ckpt_stage_4k.pt` (`763`), `ckpt_stable.pt` (`1,220`), `ckpt_final.pt` & `ckpt_final_ema.pt` (`1,526`), running both current-length validation and `2K` short-context regression at every transition.

---

## 5. Phase 3 — 8K Pilot Decision Gate

**Command:** `python -m models.osprey50.eval --ckpt runs/osprey50/osprey50_pilot_8k_v1/ckpt_final_ema.pt --eval-jsonl data/osprey50_pilot_8k/eval/dev_8192.jsonl --include-ablations --out-json runs/osprey50/osprey50_pilot_8k_v1/eval_dev_8k.json`

Evaluates `200` dev worlds per family (`800` worlds = `2,400` counterfactual episodes) across:
- **Context controls:** `exact_c12_work`, `exact_c12_direct`, `local_only_c12_work`, `oracle_c12_work`, `evidence_removed_c12_work`.
- **Depth & ROLM ablations:** `exact_c6_work`, `exact_c9_work`, `rolm4_c12_work` (`1,3,6,10`), `rolm3_c12_work` (`1,3,7`), `frozen_c12_work`, `upstream_spans_c12_work` (`4/61`).
- **Teacher-forced audit:** KL (nats), top-1 flip rate, and adjacent-cycle query cosine similarity at identical histories.

**Go/No-Go Threshold to proceed to Phase 4:**
1. `exact_c12_work` beats `exact_c12_direct` by **`>= +5.0 pp`** on complete `(base, edit, control)` multi-step triples.
2. `exact_c12_work` strictly beats `local_only_c12_work` on distant evidence (`early` / `middle` / `spread` placements).
3. If the gate fails, diagnose data/core before spending 1B-scale compute.

---

## 6. Phase 4 — Scale-Up: Full 1B From-Scratch 32K Ladder (`scratch_32k`)

**Queue:** [`queues/osprey50_scratch_32k.yaml`](../queues/osprey50_scratch_32k.yaml)  
**Total Budget:** **`15,259` updates** × `65,536` scheduled positions = **`1,000,013,824` scheduled positions** (exact match to the LoopLong-inspired table in `osprey50_concept.md`).

### 6.1 Stage Schedule (`scratch_32k`)

| Stage | Updates (1-indexed) | Scheduled Pos | Seq Len | `mb × accum` | Work / Ans Caps | Max Prompt | Cycle Sampling | Data Mix (`work / direct / replay`) |
|---|---:|---:|---:|---|---:|---:|---|---|
| **`2k`** | `1 – 10,681` (`10,681`) | `699,990,016` | `2,048` | `4 × 8` | `256 / 64` | `1,724` | Progressive (`C6` → `C6/9` → `C6/9/12`) | `15% / 5% / 80%` |
| **`8k`** | `10,682 – 12,207` (`1,526`) | `100,007,936` | `8,192` | `1 × 8` | `512 / 128` | `7,548` | `C=6/9/12` (`0.2/0.3/0.5`) | `60% / 20% / 20%` |
| **`16k`** | `12,208 – 13,733` (`1,526`) | `100,007,936` | `16,384` | `1 × 4` | `2,048 / 256` | `14,076` | `C=6/9/12` (`0.2/0.3/0.5`) | `60% / 20% / 20%` |
| **`32k`** | `13,734 – 15,259` (`1,526`) | `100,007,936` | `32,768` | `1 × 2` | `4,096 / 512` | `28,156` | `C=6/9/12` (`0.2/0.3/0.5`) | `60% / 20% / 20%` |
| **Total** | **`15,259`** | **`1,000,013,824`** | | | | | | |

### 6.2 Optimization & Checkpoints (`scratch_32k`)

- **Optimizer:** Mantis defaults (`AdamW = 4.0e-4`, `Muon = 3.0e-3`, `core_lr_mult = 0.7`, `grad_clip = 1.0`, `seed = 1729`).
- **LR Curve:** `458`-update linear warmup (`3%`) → constant hold through update `12,207` (`80%`, exact end of `8k` stage — saves `ckpt_stable.pt`) → linear decay `12,208..15,259` across `16k` & `32k` to `0.1×` peak (`4.0e-5` / `3.0e-4`).
- **EMA:** `0.995` over cooldown updates `12,208..15,259`.
- **Stage Checkpoints:** `ckpt_stage_2k.pt` (`10,681`), `ckpt_stage_8k.pt` / `ckpt_stable.pt` (`12,207`), `ckpt_stage_16k.pt` (`13,733`), `ckpt_final.pt` & `ckpt_final_ema.pt` (`15,259`).
- **Optional Fast Extension (`adapt_32k`):** `8k` (`763`) → `16k` (`1,526`) → `32k` (`1,526`) = `3,815` updates (`250M` positions) continuing from a passing `pilot_8k` EMA checkpoint with fresh 100-update warmup and `1e-4 / 7.5e-4` peak LRs.

---

## 7. Phase 5 — Final Promotion Evaluation (`2K / 8K / 16K / 32K`)

Run `models.osprey50.eval` on the held-out `test_{2048,8192,16384,32768}.jsonl` splits (`1,000` unseen worlds per target length = `3,000` episodes per length) and verify clustered 95% paired bootstrap intervals:
- **Final accuracy delta (ROLM C12 vs Exact C12 work):** lower 95% CI bound **`> -1.0 pp`**.
- **Complete triple delta (ROLM C12 vs Exact C12 work):** lower 95% CI bound **`> -2.0 pp`**.
- **Measured end-to-end throughput:** **`>= 1.2×`** at target serving batch size (`B=1` and `B=32` where memory permits).
- Report the largest length tier that clears all three thresholds; fall back to exact attention outside supported lengths.

---

## 8. CLI Audit Commands

```sh
# Inspect exact stage tables, LR curves, and sampled depth counts
.venv/bin/python -m models.osprey50.schedule --recipe pilot_8k
.venv/bin/python -m models.osprey50.schedule --recipe scratch_32k
.venv/bin/python -m models.osprey50.schedule --recipe adapt_32k

# Dry-run queue manifests before submitting to popos
uv run hula-q submit queues/osprey50_pilot_8k.yaml --dry-run
uv run hula-q submit queues/osprey50_scratch_32k.yaml --dry-run
```
