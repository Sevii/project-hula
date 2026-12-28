# Text Pretraining Data Format — Project Hula

This document specifies the exact format required for natural-language text datasets (such as our FineWeb-Edu prose slice) to flow cleanly through Project Hula's tokenizer, Rust shard packer (`hula-pack`), and memory-mapped training dataloader (`shared/data.py`).

---

## 1. Pipeline Overview

```text
Raw documents (.jsonl or .jsonl.zst)          # One JSON object per line: {"text": "..."}
        │
        ▼  crates/hula-pack (8,192-vocab BPE tokenizer, appends <|eos|>)
Packed binary shards (.bin + manifest.json)   # Flat little-endian uint16 token stream
        │
        ▼  shared/data.py (MultiDomainDataLoader / DomainShardStream)
Training batches [B, 4096]                    # Stratified 60/30/10 domain mix, zero-copy mmap
```

---

## 2. Raw Document Format (`.jsonl` / `.jsonl.zst`)

### 2.1 Accepted Files & Compression
- **File extensions:** `.jsonl` (uncompressed UTF-8) or `.jsonl.zst` (Zstandard-compressed UTF-8, recommended — level `3` cuts disk usage ~3×).
- **Discovery:** `hula-pack` recursively scans any files or directories passed to `--inputs`, sorts matched paths lexicographically, and ignores all other extensions.
- **Recommended directory layout:** Keep `train/` and `val/` strictly separate from the start:
  ```text
  <dataset_name>/
  ├── train/
  │   ├── part_000.jsonl.zst
  │   └── part_001.jsonl.zst
  └── val/
      └── val_000.jsonl.zst
  ```

### 2.2 Required JSON Line Schema
Each non-empty line must be a valid single-line UTF-8 JSON object containing a **`"text"`** string field:

```json
{"text": "The Independent Jane\n\nFor all the love, romance and scandal in Jane Austen's books..."}
```

Optional metadata fields (such as `"meta"` or `"source"`) are allowed and ignored by `hula-pack`:

```json
{"text": "Scaevola taccada is a dense, spreading shrub...", "meta": {"source": "fineweb-edu", "score": 4}}
```

- **Strict requirements:**
  - **One document per line** (literal newlines inside the document must be JSON-escaped as `\n`, never raw line breaks).
  - `"text"` must be a JSON string. Empty strings (`""`) and malformed JSON lines are silently skipped by `hula-pack`.
  - Valid UTF-8 encoding throughout.

### 2.3 Text Content & Cleaning Rules
1. **Do NOT insert special tokens manually:**
   - `hula-pack` encodes each document with `add_special_tokens = false` and **automatically appends `<|eos|>`** (ID `1` in our 8,192 BPE tokenizer) after every document.
   - Strip or avoid literal special-token strings (`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|rsv0|>`..`<|rsv4|>`) inside raw document text so they cannot inject false document boundaries.
2. **Preserve natural formatting:**
   - Keep standard paragraph newlines (`\n\n`), punctuation, capitalization, and lists. Our byte-level BPE tokenizer encodes arbitrary UTF-8 losslessly with single-digit splitting (`[0-9]`).
3. **Quality & deduplication hygiene:**
   - Remove web-scrape boilerplate (cookie notices, navigation menus, repeated headers/lead paragraphs, comment-count footers).
   - Deduplicate exact or near-duplicate documents — especially across the `train/` vs. `val/` boundary so held-out validation loss stays uncontaminated.
   - Scrub any secrets/PII if ingesting private or local corpora (see `data_build/build_corpus.py`).
4. **Document length guidance:**
   - Our FineWeb-Edu slice has a median length of **~2,940 chars** (~800–900 tokens), `p10 ≈ 980` chars, `p90 ≈ 9,130` chars.
   - Filter out very short fragments (e.g., `< 100–200` chars) that waste `<|eos|>` boundaries without carrying coherent prose.
   - Very long documents (books/papers `> 4,096` tokens) are fine — `hula-pack` streams them continuously across blocks — but if mixing multiple sources in one directory, balance them across shard files or cap each input file with `--max-tokens-per-file`.

---

## 3. Packed Binary Shard Format (`hula-pack`)

Training never reads `.jsonl.zst` files directly. Every domain must be pre-tokenized into flat `uint16` shards using `crates/hula-pack`.

### 3.1 Packing Commands
```bash
# Train split (e.g., 1.2B tokens across 100M-token shards)
./target/release/hula-pack \
  --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
  --inputs ~/Projects/trainingdata/my_prose/train \
  --out-dir ~/Projects/trainingdata/my_shards/prose/train \
  --domain prose \
  --shard-tokens 100000000 \
  --max-tokens 1200000000

# Validation split (disjoint holdout, ~5M tokens)
./target/release/hula-pack \
  --tokenizer ~/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
  --inputs ~/Projects/trainingdata/my_prose/val \
  --out-dir ~/Projects/trainingdata/my_shards/prose/val \
  --domain prose_val \
  --max-tokens 5000000
```

> **Balancing multi-source corpora:** If `--inputs` contains multiple files of wildly different sizes (e.g., Wikipedia + books + web prose), pass `--max-tokens-per-file <N>` so one large file cannot crowd out the others before `--max-tokens` is reached.

### 3.2 Binary & Manifest Specification
- **Shard files:** Named `<domain>_0000.bin`, `<domain>_0001.bin`, ...
  - Raw contiguous **little-endian `uint16`** token IDs (2 bytes/token; requires `vocab_size <= 65,535`).
  - Default `100,000,000` tokens per shard = `200,000,000` bytes (~`190.7 MiB`).
  - Documents are packed back-to-back with `<|eos|>` (`id = 1`) between them — **no `<|pad|>` tokens**.
- **Manifest (`manifest.json`):** Written in each split directory (`train/manifest.json`, `val/manifest.json`) and required by `DomainShardStream`:
  ```json
  {
    "domain": "prose",
    "dtype": "uint16",
    "vocab_size": 8192,
    "eos_id": 1,
    "total_tokens": 1200000000,
    "total_docs": 924683,
    "shards": [
      { "file": "prose_0000.bin", "tokens": 100000000 },
      { "file": "prose_0001.bin", "tokens": 100000000 }
    ]
  }
  ```

---

## 4. Expected Training Directory Layout & Dataloader Behavior

`shared/data.py` (`MultiDomainDataLoader`) expects a root shard directory containing one subdirectory per configured domain, each with `train/` and `val/`:

- **3-domain v1 layout (`loop30_shards`, `probeloop50_shards`):** `60% prose / 30% code / 10% synth`
- **4-domain v2 layout (`shared_shards_v2`, for Gecko and future models):** `45% prose / 15% science / 30% code / 10% synth`, adding `science/` packed from `proof-pile-2` (`400M` `open-web-math` + `200M` `arxiv` train; `3M` + `2M` val):

```text
<shards_root>/
├── prose/
│   ├── train/  (manifest.json + prose_0000.bin .. prose_0011.bin)
│   └── val/    (manifest.json + prose_val_0000.bin)
├── science/    # v2+ (Gecko & future models): Proof-Pile-2 open-web-math (2/3) + arxiv (1/3)
│   ├── train/  (manifest.json + science_owm_0000..0003.bin + science_arxiv_0000..0001.bin)
│   └── val/    (manifest.json + science_val_owm_0000.bin + science_val_arxiv_0000.bin)
├── code/
│   ├── train/  (manifest.json + code_0000.bin ..)
│   └── val/    (manifest.json + code_val_0000.bin)
└── synth/
    ├── train/  (manifest.json + synth_0000.bin ..)
    └── val/    (manifest.json + synth_val_0000.bin)
```

*(You can mix and match domains across experiments using symlinks — e.g., `shared_shards_v2/{prose,code,synth} -> ../probeloop50_shards/{prose,code,synth}` — with zero extra disk usage.)*

### How `DomainShardStream` Slices Shards
1. **Block partitioning:** The concatenated token stream of a split is divided into non-overlapping `seq_len`-token blocks (`4,096` tokens + 1 next-token lookahead).
2. **Deterministic block permutation:** Blocks are shuffled once across all shards using a fixed seed independent of `token_offset`. That ensures:
   - Multiple input sources/files are mixed uniformly from step 1.
   - Stage 1 (`token_offset = 0`) and Stage 2 (`token_offset = 1_000_000_000`) consume **strictly disjoint blocks** with zero overlap.
3. **Minimum size requirement:** Every split (`train` and `val`) must contain at least `seq_len + 2` tokens (`4,098` tokens) — and `val` should ideally hold at least **`2M–5M` tokens** so fixed validation batches span diverse, non-overlapping blocks.
4. **Domain token budget:** At the default `60%` prose mix, prepare at least `0.60 × (Stage 1 + Stage 2 tokens)` unique prose tokens (e.g., `720M` minimum for `1B + 200M`; `1.2B` gives comfortable headroom up to `2B` total tokens with zero repeats).

---

## 5. Quick Pre-Flight Validation Checklist

Before training on a new text corpus, verify:

- [ ] **Valid UTF-8 JSONL with `"text"` key** on every line (no raw embedded newlines, no empty-only files).
- [ ] **Zero train/val overlap** (disjoint source shards or hash-deduplicated).
- [ ] **No literal `<|eos|>` / `<|bos|>` strings** leaked inside document bodies.
- [ ] **Same `tokenizer.json`** used across all domains in a shard root (`vocab_size == 8192`, `eos_id == 1`).
- [ ] **Smoke-test loading with `DomainShardStream`:**
  ```bash
  uv run python -c '
  from pathlib import Path
  from shared.data import DomainShardStream
  ds = DomainShardStream(Path("~/Projects/trainingdata/my_shards/prose/train").expanduser(), seq_len=4096)
  x, y = ds.next_sequence()
  print("OK:", ds.total_tokens, "tokens,", ds.num_blocks, "blocks, sample shape:", x.shape, "min/max id:", x.min(), x.max())
  '
  ```
