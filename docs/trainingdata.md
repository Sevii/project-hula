# Project Hula — Training Data Index & Guide

> **Last updated:** 24 Dec 2026  
> **Two storage locations:**
> - **Heavy pretraining corpora, packed `.bin` shards & reasoning traces (`~65.7 GB`):** `popos:/home/nsledgianowski/Projects/trainingdata/`
> - **Post-training (SFT), PrOntoQA, curation pilots & frozen eval suites (`~440 MB`):** repo-local [`data/`](../data/) (synced between Mac and `popos`)

---

## Quick Index

1. [At-a-Glance Summary](#1-at-a-glance-summary)
2. [Tokenizers](#2-tokenizers)
3. [Raw Pretraining & Reasoning Corpora (`popos:~/Projects/trainingdata/`)](#3-raw-pretraining--reasoning-corpora-poposprojectstrainingdata)
4. [Pre-Tokenized `.bin` Shard Sets (`popos:~/Projects/trainingdata/`)](#4-pre-tokenized-bin-shard-sets-poposprojectstrainingdata)
5. [Post-Training, SFT & Reasoning Datasets (Repo `data/`)](#5-post-training-sft--reasoning-datasets-repo-data)
6. [Frozen Evaluation Datasets (`data/eval/`)](#6-frozen-evaluation-datasets-dataeval)
7. [Data Format Cheat Sheet](#7-data-format-cheat-sheet)
8. [Coverage & Gaps for Scaling to `300M–1B` Models](#8-coverage--gaps-for-scaling-to-300m1b-models)

---

## 1. At-a-Glance Summary

| Category | Location | Disk Size | Approximate Volume | Primary Use |
| :--- | :--- | ---: | ---: | :--- |
| **Raw Pretraining Corpora** | `popos:~/Projects/trainingdata/` | `~54.5 GB` | **~55–60B unique tokens** *(~90% math/science)* | Source pool for packing model shard sets |
| **Pre-Tokenized `.bin` Shards** | `popos:~/Projects/trainingdata/*_shards/` | `~11.0 GB` | **~4.9B packed tokens** *(unique across 5 shard sets)* | Direct GPU pretraining (`MultiDomainDataLoader`) |
| **Frontier Reasoning Traces** | `popos:~/Projects/trainingdata/OpenFrontier-10K/` | `103 MB` | `10,051` SFT + `1,064` DPO + `2,084` RL rows | Cooldown/mid-training, filtered SFT, SimPO/DPO, RFT |
| **Post-Training (SFT / PrOntoQA / Curation)** | Repo `data/` | `~425 MB` | `22k` active SFT rows, `200k` PrOntoQA, `45k` audited Lua | SFT (`shared/posttrain`), RL curation |
| **Frozen Eval Suites** | Repo `data/eval/` | `15.9 MB` | `360` instructions, `2,723` math/Lua, Quick/Mid sources | Leak-free benchmark evaluation |

---

## 2. Tokenizers

| Directory (`popos:~/Projects/trainingdata/`) | Vocab | Special / Added Tokens | Used By |
| :--- | ---: | :--- | :--- |
| **`loop30_tokenizer/`** *(also copied at `data/lua_sft/tokenizer.json`)* | **`8,192`** | `<\|bos\|>`, `<\|eos\|>`, `<\|pad\|>`, `<\|rsv0\|>`..`<\|rsv4\|>` | `loop30`, `probeloop50`, `shrew16`, `trapdoor24`, `sft_reviewed_v9`, `smol_sft_v1` |
| **`gecko50_tokenizer/`** | **`16,384`** | `<\|pad\|>`, `<\|bos\|>`, `<\|eos\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|reason\|>`, `<\|direct\|>`, `<think>`, `</think>`, `<answer>`, `</answer>` | `gecko50` (`gecko50_1B`, `ctrl_nonlooped_1303M`) |

Both are byte-level BPE tokenizers with single-digit isolation so arithmetic and pointer indices tokenize cleanly one digit at a time.

---

## 3. Raw Pretraining & Reasoning Corpora (`popos:~/Projects/trainingdata/`)

### 3.1 Large Source Corpora

| Directory | Disk Size | Format | Est. Unique Tokens | Contents & Notes |
| :--- | ---: | :--- | ---: | :--- |
| **`proof-pile-2/`** | **`51.08 GB`** | `.jsonl.zst` | **~50–55B** | Full `EleutherAI/proof-pile-2` (`{"text", "meta"}`):<br>• `arxiv/` (`25.86 GB`, ~28–29B tok, 100 train/val/test shards)<br>• `open-web-math/` (`17.56 GB`, ~14–15B tok, 63 train shards)<br>• `algebraic-stack/` (`7.66 GB`, ~10–11B tok, 17 math/code langs: Python, Lean, Coq, Agda, Julia, C++, TeX, etc.) |
| **`english_prose/`** | **`2.59 GB`** | `.jsonl.zst` | **~1.8–2.2B** | Filtered `FineWeb-Edu` (`train/` `2.57 GB`, `val/` `0.02 GB`). Primary clean English prose source across all current Hula models. |
| **`dclm_edu/`** | **In progress** *(~7.5 GB @ 5B tok)* | `.jsonl.zst` | **5B target** *(expandable)* | Filtered `HuggingFaceTB/dclm-edu` (`edu_int_score > 3` → scores `4–5`, top `5.2%`, English; `meta` preserves `edu_score` & `edu_int_score`). Fetched via [`scripts/fetch_dclm_edu.py`](../scripts/fetch_dclm_edu.py) (`~60M` tok / `~89 MB` per shard). |
| **`OpenFrontier-10K/`** | **`103 MB`** | `.parquet` | **~30–50M** *(13,199 total rows)* | Verified multi-teacher frontier reasoning traces (`aimar00/OpenFrontier-10K`, MIT license, 13-gram decontaminated). See [§3.3](#33-openfrontier-10k-breakdown). |
| **`hula_custom/`** | **`51 MB`** | `.jsonl.zst` | **~45–55M** | Custom-collected permissive code (`code_corpus/`, `40 MB`), docs (`docs_corpus/`, `10 MB`), and native holdout (`holdout_native/`). Has `MANIFEST.json`. |
| **`lua_corpus/`** | **`10 MB`** | `.jsonl.zst` | **~14–16M** | Permissively licensed Lua 5.4 open-source code & docs (`code_corpus/`, `docs_corpus/`). Source for `gecko50_shards/lua` and `trapdoor24_shards/lua_oss`. |

### 3.2 Procedural Synthetic & Staging Directories

| Directory | Disk Size | Format | Purpose |
| :--- | ---: | :--- | :--- |
| **`loop30_synth/`** | `192 MB` | `.jsonl.zst` + `eval/*.jsonl` | v1 `hula-synth` algorithmic puzzles (arithmetic, Dyck counters, S5 permutations, pointer chasing, variable tracking) + `eval/` (`val_id`, `val_ood`, `pointer_grid`). |
| **`probeloop50_synth/`** | `199 MB` | `.jsonl.zst` + `eval/*.jsonl` | ProbeLoop-50M synthetic puzzles (adds edit-sensitivity triplets). |
| **`shared_synth_v2/`** | `179 MB` | `.jsonl.zst` + `eval/*.jsonl` | Fixed v2 `hula-synth` (resolves v1 `graph_edit` self-loop bug; shared across Gecko/Shrew/Trapdoor). |
| **`gecko50_staging/`** | `81 MB` | `.jsonl` | Intermediate staged Lua + PrOntoQA JSONL used to build `gecko50_shards/`. |
| **`trapdoor24_shards_staging/`** | `284 MB` | `.jsonl.zst` / `.jsonl` | Intermediate raw structured JSONL for Trapdoor Spider (`synth_structured_raw/`, `lua_exec_raw/`, `lua_oss/`, `prontoqa_raw/`). |

### 3.3 `OpenFrontier-10K/` Breakdown

| Split (`data/*/train-00000-of-00001.parquet`) | Size | Rows | Schema & Intended Use |
| :--- | ---: | ---: | :--- |
| **`default`** | `92 MB` | `10,051` | `messages`, `prompt`, `reasoning`, `solution`, `domain`, `difficulty`, `output_tokens`, `verified`. Domains: `ai_research` (`2,803`), `terminal_code` (`2,227`), `ml_math` (`1,763`), `kernel` (`1,440`), `cyber` (`532`), `low_refusal_aligned` (`314`), `ai_ml_research` (`250`), `long_context` (`228`), `omniscience_cal` (`210`), `engineering_swe` (`191`), `calibration_style` (`93`). Median full length ~`1,550` tokens (p90 >`8k`). Best for **WSD cooldown mid-training** (all scales) and **length-filtered SFT** (`50M–1B`). |
| **`preferences`** | `5.5 MB` | `1,064` | `prompt`, `chosen`, `rejected`, `rejected_reason`, `domain`. Programmatically verified pass vs. real frontier failure. Best for **SimPO / DPO** after SFT. |
| **`rollouts`** | `5.7 MB` | `2,084` | `prompt`, `completion`, `passed`, `reward`, `advantage`, `domain`. Pre-scored multi-attempt rollouts for **RFT / offline GRPO / RLVR**. |

---

## 4. Pre-Tokenized `.bin` Shard Sets (`popos:~/Projects/trainingdata/`)

> **Planned cleanup (after `trapdoor24_1B` finishes):** Going forward, compiled `.bin` shards will live **outside** `~/Projects/trainingdata/` in a dedicated **`~/Projects/hula_shards/`** directory with **one unified mega shard pool per tokenizer** (`shards_8k/`, future `shards_32k/`), leaving `~/Projects/trainingdata/` strictly for permanent raw/source datasets. Do not move or delete `loop30_shards/`, `shared_shards_v2/`, or `trapdoor24_shards/` until `trapdoor24_1B` completes (active symlinks).

All shard sets store `uint16` token IDs (`2 bytes/token`) with per-split `manifest.json` metadata. Newer sets reuse `prose`/`code`/`science` via symlinks to avoid duplicating disk space.

### 4.1 `loop30_shards/` — `8k` vocab · `2.11B` tokens (`4.22 GB`, `stream`)
Baseline 3-domain shard set built for **Loop30** (`29.4M`) and reused by **ProbeLoop** / **Shrew** / **Trapdoor** via symlinks.

| Split | Tokens | Mode |
| :--- | ---: | :--- |
| `prose/train` · `prose/val` | `1,200.00M` · `5.00M` | `stream` |
| `code/train` · `code/val` | `600.00M` · `5.00M` | `stream` |
| `synth/train` · `synth/val` | `300.00M` · `0.53M` | `stream` |

### 4.2 `probeloop50_shards/` — `8k` vocab · `2.11B` effective (`0.60 GB` own + symlinks, `stream`)
Frozen shard set for **ProbeLoop-50M** (`stage1_warmstart`, `stage2a_probeloop50`, `stage2b_ctrl_recurrence`). Kept untouched for strict apples-to-apples comparisons.
- Symlinks `prose/` and `code/` → `../loop30_shards/{prose,code}`
- Own `synth/train` (`300.00M`) and `synth/val` (`0.53M`) from `probeloop50_synth/`.

### 4.3 `shared_shards_v2/` — `8k` vocab · `2.71B` effective (`1.81 GB` own + symlinks, `stream`)
Shared 4-domain shard set used by **Shrew-16M** and reused by **Trapdoor Spider**.
- Symlinks `prose/` and `code/` → `../probeloop50_shards/{prose,code}` (`1,800M` train)
- Own `science/train` (`600.00M`) · `science/val` (`5.00M`) from `proof-pile-2` (`arxiv` + `open-web-math`)
- Own `synth/train` (`300.00M`) · `synth/val` (`0.47M`) from `shared_synth_v2/`.

### 4.4 `gecko50_shards/` — `16k` vocab · `1.40B` tokens (`2.79 GB`, `stream`)
5-domain shard set tokenized with `gecko50_tokenizer/` for **Gecko-50M** (`gecko50_1B`, `ctrl_nonlooped_1303M`).

| Split | Tokens | Source |
| :--- | ---: | :--- |
| `prose/train` · `prose/val` | `800.00M` · `5.00M` | `english_prose` (FineWeb-Edu) |
| `code/train` · `code/val` | `320.00M` · `5.00M` | `proof-pile-2/algebraic-stack` + OSS |
| `math_synth/train` · `math_synth/val` | `240.00M` · `5.00M` | `open-web-math` + `shared_synth_v2` |
| `lua/train` · `lua/val` | `13.19M` · `0.58M` | `lua_corpus` |
| `prontoqa/train` · `prontoqa/val` | `7.98M` · `0.23M` | `data/prontoqa/100k_v1/full` (`75%` CoT / `25%` direct) |

### 4.5 `trapdoor24_shards/` — `8k` vocab · `2.92B` effective (`1.55 GB` own + symlinks, `binpack + roles + paired`)
Upgraded shard set built per [`TRAINING_FIXES_PLAN.md`](../TRAINING_FIXES_PLAN.md) for **Trapdoor Spider (`trapdoor24`)**. Introduces whole-puzzle bin-packing (`stride=2049` for `T=2,048`), parallel `.role.bin` loss masks (`0=pad, 1=prompt, 2=answer+eos`), difficulty ramps (`train_easy` → `train`), and lockstep counterfactual twin pairs (`twin_a`/`twin_b`).

| Split | Tokens | Pack Mode | Notes |
| :--- | ---: | :--- | :--- |
| `prose/` *(symlink)* | `1,200.00M` (+ `5M` val) | `stream` | → `loop30_shards/prose` |
| `code/` *(symlink)* | `600.00M` (+ `5M` val) | `stream` | → `loop30_shards/code` |
| `science/` *(symlink)* | `600.00M` (+ `5M` val) | `stream` | → `shared_shards_v2/science` |
| `synth/train` · `synth/val` | `322.36M` · `0.59M` | `binpack (2049) +roles` | Whole-puzzle `shared_synth_v2` with answer upweighting |
| `prontoqa/train/{twin_a,twin_b}` | `37.84M` × 2 (`75.68M`) | `binpack (2049) +roles` | Counterfactual direct PrOntoQA pairs (`1–3` hops) |
| `prontoqa/train_easy/{twin_a,twin_b}` | `7.43M` × 2 (`14.86M`) | `binpack (2049) +roles` | Easy ramp (`0–200M` tokens); `val` = `0.12M` × 2 |
| `lua_exec/train` · `train_easy` · `val` | `47.23M` · `11.35M` · `0.49M` | `binpack (2049) +roles` | Procedural Lua 5.4 direct execution (verified vs `lua.wasm`) |
| `lua_exec_pairs/train/{twin_a,twin_b}` | `13.31M` × 2 (`26.62M`) | `binpack (2049) +roles` | Single-edit counterfactual Lua execution twins (`train_easy` = `3.03M` × 2) |
| `lua_oss/train` · `lua_oss/val` | `14.65M` · `0.65M` | `stream` | Clean Lua 5.4 OSS code & docs (`95/5` whole-doc holdout) |

---

## 5. Post-Training, SFT & Reasoning Datasets (Repo `data/`)

| Directory (`data/`) | Size | Rows / Contents | Status & Purpose |
| :--- | ---: | :--- | :--- |
| **`sft_reviewed_v9/`** | `10.3 MB` | `1,000` Lua + `1,000` Assistant (`candidates_1000/`, `expansion_900/`) | **Active reviewed SFT baseline** (used in `shrew16_sft_v9_*` runs; see [`docs/shrew16_sft_v9_results.md`](shrew16_sft_v9_results.md)). |
| **`smol_sft_v1/`** | `46.1 MB` | `20,000` screened Smol-SmolTalk assistant conversations | **Active general chat expansion** (see [`docs/smol_sft.md`](smol_sft.md)); pairs with `sft_reviewed_v9` for 22k-row SFT. |
| **`prontoqa/100k_v1/`** | `284.8 MB` | `100,000` `direct.jsonl` + `100,000` `reason.jsonl`, `expansion/` (`20k`), `pilot/` (`1k`), plus `full/{dev (3k), test_in_range (6k), test_depth (4k)}` | Counterfactual 1–3 hop (train/dev/test_in_range) and 4–5 hop (OOD `test_depth`) logic benchmark & SFT/pretrain source (see [`PRONTOQA_100K_DATA_PLAN.md`](../PRONTOQA_100K_DATA_PLAN.md)). |
| **`ling_lua_audit/`** | `57.5 MB` | `45,285` audited rows (`text.jsonl`, `wasm.jsonl`, `12,657` `crosschecks.jsonl`) | Audit of `MnemicAI/Ling-Coder-SFT-English-Clean` Lua shard against `lua.wasm`. |
| **`ling_lua_plan/`** | `4.1 MB` | `inventory.csv`, `pilot.csv`, `packets/batch_01..10.jsonl` (`100` pilot rows) | Active curation pipeline to turn Ling-Coder Lua into compact verified SFT & RL tasks (see [`LING_CODER_LUA_PLAN.md`](../LING_CODER_LUA_PLAN.md)). |
| **`lua_sft/`** & **`assistant_sft/`** | `14.9 MB` | Original `pilot/` (`100`), `reviewed_v1/` (`100`), `candidates_1000/`, `expansion_900/`, plus **`lua_sft/lua.wasm`** & **`lua_sft/tokenizer.json`** | Generation workspace + Lua 5.4 WASM runtime and `8k` tokenizer snapshot. |
| **`sft_reviewed_v2..v8/`**, `sft_luna_v5/`, `sft_sample_review*`, `sft_validation/` | `~75 MB` | Historical review & validation snapshots (`v2` → `v8`, `2,000` validation results) | Audit trail leading up to `sft_reviewed_v9/` (see [`docs/sft_validation.md`](sft_validation.md)). |

---

## 6. Frozen Evaluation Datasets (`data/eval/`)

Never train on anything under `data/eval/`.

| Path (`data/eval/`) | Rows | What It Measures |
| :--- | ---: | :--- |
| **`instructions_v1/dev/`** | `120` | Development split for Lua + general instruction-following SFT (checked via `shared/evaluation/instructions.py`). |
| **`instructions_v1/test/`** | `240` | Blind held-out instruction-following test split (`0` cross-split hard overlaps with `dev` or `v9`). |
| **`math_lua_v1/`** | `2,723` | Executable math & Lua evaluation prompts + answer keys (see [`docs/math_lua.md`](math_lua.md)). |
| **`sources/`** (`babi.jsonl` `800`, `gym.jsonl` `3,592`, `harness.jsonl` `17,195`) + `manifest.json` | `21,587` | Frozen 4,096-token Quick & Mid evaluation suite sources (BLiMP, LAMBADA, bAbI, synth ID/OOD, pointer grid, shallow, gym; see [`docs/evaluation.md`](evaluation.md)). |

---

## 7. Data Format Cheat Sheet

- **Raw compressed corpora (`.jsonl.zst`):** One JSON object per line (`{"text": "..."}` or `{"prompt": "...", "answer": "..."}` for structured reasoning). See [`docs/text_training_data_format.md`](text_training_data_format.md).
- **Stream shards (`pack_mode = "stream"`):** Flat `uint16` `.bin` arrays (`2 bytes/tok`); `DomainShardStream` slices contiguous `seq_len + 1` windows.
- **Binpacked shards (`pack_mode = "binpack"`):** Whole documents packed into fixed `block_stride = seq_len + 1` blocks (tail padded with `<|pad|>`), paired with a `uint8` `.role.bin` sidecar (`0 = pad`, `1 = prompt`, `2 = answer + eos`) for upweighted loss and intra-document attention isolation.
- **Twin-paired shards (`twin_a/` + `twin_b/`):** Lockstep binpacked blocks so counterfactual pairs always land in adjacent rows of the same microbatch via `PairedDomainShardStream`.
- **SFT JSONL (`shared/posttrain`):** `User\n...\nAssistant\n...<|eos|>` rendered by `shared/posttrain/format.py`, supervising only the final assistant reply + `<|eos|>`.

---

## 8. Coverage & Gaps for Scaling to `300M–1B` Models

| Domain | Currently Available | Status for `16M–50M` (`1–2B` tok runs) | Needed for a `1B` Model (`20–50B` tok) |
| :--- | ---: | :--- | :--- |
| **Math / Science / LaTeX** (`proof-pile-2`) | **~50–55B tok** | Abundant | Already sufficient |
| **English Prose** (`english_prose`) | **~2.0B tok** | Sufficient | **Main gap:** add `+10–25B` tok (`FineWeb-Edu`, `DCLM-Baseline`, `Wikipedia`) |
| **General Software Code** | `~11B` math-heavy + `15M` Lua | Sufficient for tiny runs | Add `+5–12B` tok general code (`The Stack v2` / `StarCoderData`) |
| **Cooldown / Reasoning Traces** | `~30–50M` (`OpenFrontier-10K`) | Strong cooldown slice | Add `Cosmopedia-v2` / `FineMath-4+` (`2–8B` tok) |
| **SFT / Chat / RL** | `22k` SFT + `13k` OpenFrontier + `45k` raw Ling Lua | Good for pilots | Scale to `50k–200k+` verified rows (e.g., `SmolTalk` + curated `Ling-Coder Lua` + `OpenFrontier-10K`) |
