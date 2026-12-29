# Project Hula — Training Data Index & Guide

> **Last updated:** 25 Dec 2026  
> **Three storage locations:**
> - **Permanent raw pretraining corpora, reasoning traces & tokenizers (`~58.1 GB`):** `popos:/home/nsledgianowski/Projects/trainingdata/`
> - **Disposable compiled `.bin` shard caches (`~9.3 GB`):** `popos:/home/nsledgianowski/Projects/hula_shards/` (one unified pool per tokenizer, zero symlinks)
> - **Post-training (SFT), PrOntoQA, curation pilots & frozen eval suites (`~440 MB`):** repo-local [`data/`](../../data) (synced between Mac and `popos`)

---

## Quick Index

1. [At-a-Glance Summary](#1-at-a-glance-summary)
2. [Tokenizers](#2-tokenizers)
3. [Raw Pretraining & Reasoning Corpora (`popos:~/Projects/trainingdata/`)](#3-raw-pretraining--reasoning-corpora-poposprojectstrainingdata)
4. [Pre-Tokenized `.bin` Shard Pools (`popos:~/Projects/hula_shards/`)](#4-pre-tokenized-bin-shard-pools-poposprojectshula_shards)
5. [Post-Training, SFT & Reasoning Datasets (Repo `data/`)](#5-post-training-sft--reasoning-datasets-repo-data)
6. [Frozen Evaluation Datasets (`data/eval/`)](#6-frozen-evaluation-datasets-dataeval)
7. [Data Format Cheat Sheet](#7-data-format-cheat-sheet)
8. [Coverage & Gaps for Scaling to `300M–1B` Models](#8-coverage--gaps-for-scaling-to-300m1b-models)

---

## 1. At-a-Glance Summary

| Category | Location | Disk Size | Approximate Volume | Primary Use |
| :--- | :--- | ---: | ---: | :--- |
| **Raw Pretraining Corpora** | `popos:~/Projects/trainingdata/` | `~58.1 GB` | **~60–65B unique tokens** *(~85% math/science, ~7B prose)* | Source pool for packing model shard pools |
| **Pre-Tokenized `.bin` Shards** | `popos:~/Projects/hula_shards/` | `~9.3 GB` | **~4.6B packed tokens** (`shards_8k/` + `shards_16k/`) | Direct GPU pretraining (`MultiDomainDataLoader`) |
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
| **`dclm_edu/`** | **`6.9 GB`** | `.jsonl.zst` | **~5.00B** | Filtered `HuggingFaceTB/dclm-edu` (`edu_int_score > 3` → scores `4–5`, top `5.2%`, English; `82` train shards / `3.35M` docs + `1` val shard). Fetched via [`scripts/fetch_dclm_edu.py`](../../scripts/fetch_dclm_edu.py). |
| **`OpenFrontier-10K/`** | **`103 MB`** | `.parquet` | **~30–50M** *(13,199 total rows)* | Verified multi-teacher frontier reasoning traces (`aimar00/OpenFrontier-10K`, MIT license, 13-gram decontaminated). See [§3.3](#33-openfrontier-10k-breakdown). |
| **`hula_custom/`** | **`50 MB`** | `.jsonl.zst` | **~45–55M** | Custom-collected permissive code (`code_corpus/`, `40 MB`), docs (`docs_corpus/`, `10 MB`), and native holdout (`holdout_native/`). Has `MANIFEST.json`. |
| **`lua_corpus/`** | **`9.8 MB`** | `.jsonl.zst` | **~14–16M** | Permissively licensed Lua 5.4 open-source code & docs (`code_corpus/`, `docs_corpus/`). Source for `shards_16k/lua` and `shards_8k/lua_oss`. |

### 3.2 Procedural Synthetic & Structured Raw Datasets

| Directory | Disk Size | Format | Purpose |
| :--- | ---: | :--- | :--- |
| **`shared_synth_v2/`** | `172 MB` | `.jsonl.zst` + `eval/*.jsonl` | Fixed v2 `hula-synth` (resolves v1 `graph_edit` self-loop bug; primary procedural synthetic source & eval). |
| **`trapdoor24_icot/`** | `76 MB` | `.jsonl` | Raw iCoT pointer-chasing & PrOntoQA counterfactual pairs (`pointer_{train,val}.jsonl`, `prontoqa_*_pairs.jsonl`). |
| **`loop30_synth/`** | `183 MB` | `.jsonl.zst` + `eval/*.jsonl` | Legacy v1 `hula-synth` algorithmic puzzles + `eval/` (`val_id`, `val_ood`, `pointer_grid`). |
| **`probeloop50_synth/`** | `190 MB` | `.jsonl.zst` + `eval/*.jsonl` | Legacy ProbeLoop-50M synthetic puzzles + `eval/` (adds `edit_sensitivity.jsonl`). |

### 3.3 `OpenFrontier-10K/` Breakdown

| Split (`data/*/train-00000-of-00001.parquet`) | Size | Rows | Schema & Intended Use |
| :--- | ---: | ---: | :--- |
| **`default`** | `92 MB` | `10,051` | `messages`, `prompt`, `reasoning`, `solution`, `domain`, `difficulty`, `output_tokens`, `verified`. Domains: `ai_research` (`2,803`), `terminal_code` (`2,227`), `ml_math` (`1,763`), `kernel` (`1,440`), `cyber` (`532`), `low_refusal_aligned` (`314`), `ai_ml_research` (`250`), `long_context` (`228`), `omniscience_cal` (`210`), `engineering_swe` (`191`), `calibration_style` (`93`). Median full length ~`1,550` tokens (p90 >`8k`). Best for **WSD cooldown mid-training** (all scales) and **length-filtered SFT** (`50M–1B`). |
| **`preferences`** | `5.5 MB` | `1,064` | `prompt`, `chosen`, `rejected`, `rejected_reason`, `domain`. Programmatically verified pass vs. real frontier failure. Best for **SimPO / DPO** after SFT. |
| **`rollouts`** | `5.7 MB` | `2,084` | `prompt`, `completion`, `passed`, `reward`, `advantage`, `domain`. Pre-scored multi-attempt rollouts for **RFT / offline GRPO / RLVR**. |

---

## 4. Pre-Tokenized `.bin` Shard Pools (`popos:~/Projects/hula_shards/`)

All compiled `.bin` shards live outside `~/Projects/trainingdata/` in **`~/Projects/hula_shards/`**, organized as **one unified mega shard pool per tokenizer** with zero symlinks. Every shard stores `uint16` token IDs (`2 bytes/token`) with per-split `manifest.json` metadata. `MultiDomainDataLoader` automatically resolves `<domain>_<seq_len>/` when `prefer_binpack=True` (used by `trapdoor24`) and `<domain>/` stream directories otherwise.

### 4.1 `shards_8k/` — `8k` vocab (`loop30_tokenizer`) · `~3.21B` tokens (`~6.7 GB`)
Unified pool for **`loop30`**, **`probeloop50`**, **`shrew16`**, and **`trapdoor24`**.

| Directory | Tokens | Pack Mode | Notes |
| :--- | ---: | :--- | :--- |
| `prose/` | `1,200.00M` train · `5.00M` val | `stream` | FineWeb-Edu (`english_prose`) |
| `code/` | `600.00M` train · `5.00M` val | `stream` | `proof-pile-2/algebraic-stack` + `hula_custom` |
| `science/` | `600.00M` train · `5.00M` val | `stream` | `proof-pile-2` (`arxiv` + `open-web-math`) |
| `synth/` | `300.00M` train · `0.47M` val | `stream` | `shared_synth_v2` (seq-len agnostic for `loop30`/`probeloop50`/`shrew16`) |
| `lua_oss/` | `14.65M` train · `0.65M` val | `stream` | Clean Lua 5.4 OSS code & docs (`95/5` whole-doc holdout) |
| `synth_2048/` | `322.36M` train · `0.59M` val | `binpack (2049) +roles` | Whole-puzzle `shared_synth_v2` with answer upweighting (`trapdoor24`) |
| `prontoqa_2048/` | `75.68M` train · `14.86M` easy · `0.24M` val | `binpack (2049) +roles` | Lockstep counterfactual `twin_a`/`twin_b` PrOntoQA pairs (`1–3` hops) |
| `lua_exec_2048/` | `47.23M` train · `11.35M` easy · `0.49M` val | `binpack (2049) +roles` | Procedural Lua 5.4 direct execution (verified vs `lua.wasm`) |
| `lua_exec_pairs_2048/` | `26.62M` train · `6.06M` easy | `binpack (2049) +roles` | Single-edit counterfactual Lua execution `twin_a`/`twin_b` pairs |

### 4.2 `shards_16k/` — `16k` vocab (`gecko50_tokenizer`) · `1.40B` tokens (`~2.6 GB`, `stream`)
Unified pool for **`gecko50`** (`gecko50_1B`, `ctrl_nonlooped_1303M`).

| Directory | Tokens | Source |
| :--- | ---: | :--- |
| `prose/` | `800.00M` train · `5.00M` val | `english_prose` (FineWeb-Edu) |
| `code/` | `320.00M` train · `5.00M` val | `proof-pile-2/algebraic-stack` + OSS |
| `math_synth/` | `240.00M` train · `5.00M` val | `open-web-math` + `shared_synth_v2` |
| `lua/` | `13.19M` train · `0.58M` val | `lua_corpus` |
| `prontoqa/` | `7.98M` train · `0.23M` val | `data/prontoqa/100k_v1/full` (`75%` CoT / `25%` direct) |

---

## 5. Post-Training, SFT & Reasoning Datasets (Repo `data/`)

| Directory (`data/`) | Size | Rows / Contents | Status & Purpose |
| :--- | ---: | :--- | :--- |
| **`sft_reviewed_v9/`** | `10.3 MB` | `1,000` Lua + `1,000` Assistant (`candidates_1000/`, `expansion_900/`) | **Active reviewed SFT baseline** (used in `shrew16_sft_v9_*` runs; see [`docs/results/shrew16_sft_v9_results.md`](../results/shrew16_sft_v9_results.md)). |
| **`smol_sft_v1/`** | `46.1 MB` | `20,000` screened Smol-SmolTalk assistant conversations | **Active general chat expansion** (see [`docs/reviews/smol_sft.md`](../reviews/smol_sft.md)); pairs with `sft_reviewed_v9` for 22k-row SFT. |
| **`prontoqa/100k_v1/`** | `284.8 MB` | `100,000` `direct.jsonl` + `100,000` `reason.jsonl`, `expansion/` (`20k`), `pilot/` (`1k`), plus `full/{dev (3k), test_in_range (6k), test_depth (4k)}` | Counterfactual 1–3 hop (train/dev/test_in_range) and 4–5 hop (OOD `test_depth`) logic benchmark & SFT/pretrain source (see [`PRONTOQA_100K_DATA_PLAN.md`](../../PRONTOQA_100K_DATA_PLAN.md)). |
| **`ling_lua_audit/`** | `57.5 MB` | `45,285` audited rows (`text.jsonl`, `wasm.jsonl`, `12,657` `crosschecks.jsonl`) | Audit of `MnemicAI/Ling-Coder-SFT-English-Clean` Lua shard against `lua.wasm`. |
| **`ling_lua_plan/`** | `4.1 MB` | `inventory.csv`, `pilot.csv`, `packets/batch_01..10.jsonl` (`100` pilot rows) | Active curation pipeline to turn Ling-Coder Lua into compact verified SFT & RL tasks (see [`LING_CODER_LUA_PLAN.md`](../../LING_CODER_LUA_PLAN.md)). |
| **`lua_sft/`** & **`assistant_sft/`** | `14.9 MB` | Original `pilot/` (`100`), `reviewed_v1/` (`100`), `candidates_1000/`, `expansion_900/`, plus **`lua_sft/lua.wasm`** & **`lua_sft/tokenizer.json`** | Generation workspace + Lua 5.4 WASM runtime and `8k` tokenizer snapshot. |
| **`sft_reviewed_v2..v8/`**, `sft_luna_v5/`, `sft_sample_review*`, `sft_validation/` | `~75 MB` | Historical review & validation snapshots (`v2` → `v8`, `2,000` validation results) | Audit trail leading up to `sft_reviewed_v9/` (see [`docs/reviews/sft_validation.md`](../reviews/sft_validation.md)). |

---

## 6. Frozen Evaluation Datasets (`data/eval/`)

Never train on anything under `data/eval/`.

| Path (`data/eval/`) | Rows | What It Measures |
| :--- | ---: | :--- |
| **`instructions_v1/dev/`** | `120` | Development split for Lua + general instruction-following SFT (checked via `shared/evaluation/instructions.py`). |
| **`instructions_v1/test/`** | `240` | Blind held-out instruction-following test split (`0` cross-split hard overlaps with `dev` or `v9`). |
| **`math_lua_v1/`** | `2,723` | Executable math & Lua evaluation prompts + answer keys (see [`docs/guides/math_lua.md`](math_lua.md)). |
| **`sources/`** (`babi.jsonl` `800`, `gym.jsonl` `3,592`, `harness.jsonl` `17,195`) + `manifest.json` | `21,587` | Frozen 4,096-token Quick & Mid evaluation suite sources (BLiMP, LAMBADA, bAbI, synth ID/OOD, pointer grid, shallow, gym; see [`docs/guides/evaluation.md`](evaluation.md)). |

---

## 7. Data Format Cheat Sheet

- **Raw compressed corpora (`.jsonl.zst`):** One JSON object per line (`{"text": "..."}` or `{"prompt": "...", "answer": "..."}` for structured reasoning). See [`docs/guides/text_training_data_format.md`](text_training_data_format.md).
- **Stream shards (`pack_mode = "stream"`):** Flat `uint16` `.bin` arrays (`2 bytes/tok`); `DomainShardStream` slices contiguous `seq_len + 1` windows.
- **Binpacked shards (`pack_mode = "binpack"`):** Whole documents packed into fixed `block_stride = seq_len + 1` blocks (tail padded with `<|pad|>`), paired with a `uint8` `.role.bin` sidecar (`0 = pad`, `1 = prompt`, `2 = answer + eos`) for upweighted loss and intra-document attention isolation.
- **Twin-paired shards (`twin_a/` + `twin_b/`):** Lockstep binpacked blocks so counterfactual pairs always land in adjacent rows of the same microbatch via `PairedDomainShardStream`.
- **SFT JSONL (`shared/posttrain`):** `User\n...\nAssistant\n...<|eos|>` rendered by `shared/posttrain/format.py`, supervising only the final assistant reply + `<|eos|>`.

---

## 8. Coverage & Gaps for Scaling to `300M–1B` Models

| Domain | Currently Available | Status for `16M–50M` (`1–2B` tok runs) | Needed for a `1B` Model (`20–50B` tok) |
| :--- | ---: | :--- | :--- |
| **Math / Science / LaTeX** (`proof-pile-2`) | **~50–55B tok** | Abundant | Already sufficient |
| **English Prose** (`english_prose` + `dclm_edu`) | **~7.0B tok** | Abundant | Add `+8–20B` tok (`DCLM-Edu` expansion, `FineWeb-Edu`, `Wikipedia`) |
| **General Software Code** | `~11B` math-heavy + `15M` Lua | Sufficient for tiny runs | Add `+5–12B` tok general code (`The Stack v2` / `StarCoderData`) |
| **Cooldown / Reasoning Traces** | `~30–50M` (`OpenFrontier-10K`) | Strong cooldown slice | Add `Cosmopedia-v2` / `FineMath-4+` (`2–8B` tok) |
| **SFT / Chat / RL** | `22k` SFT + `13k` OpenFrontier + `45k` raw Ling Lua | Good for pilots | Scale to `50k–200k+` verified rows (e.g., `SmolTalk` + curated `Ling-Coder Lua` + `OpenFrontier-10K`) |
