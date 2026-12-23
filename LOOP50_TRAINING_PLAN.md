# Gecko-50M (`gecko50`) — Loop-50 Implementation & Training Plan

> **Codename / Model Name:** **Gecko-50M** (`arch="gecko50"`, runs under `runs/gecko50/`, e.g. `gecko50_1B`, `gecko50_ctrl_1.3B`, `pilot_gecko50_100M`)
> **Architecture Spec:** [docs/model_concepts/loop50_concept.md](docs/model_concepts/loop50_concept.md) (**49,162,880** params, 1 stem + 6 shared core blocks × `1` or `2` passes + 1 output block, `d=640`, `10×64` MHA, SwiGLU `1,664`, `16,384` byte-level BPE, `T=1,024`)
> **Hardware Target:** `popos` desktop — NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, Blackwell `sm_120`, CUDA 13.2, PyTorch `2.14.1+cu130`), AMD Ryzen 9 9950X, 64 GB RAM
> **New Data Mix Highlight:** 5-domain stratified pretraining adding **permissive Lua code & docs** (`lua_corpus/`) and **counterfactual PrOntoQA logical reasoning** (`data/prontoqa/100k_v1/`) alongside FineWeb-Edu prose, permissive multi-language code, and math/algorithmic synth.

---

## 1. Goals & Core Research Questions

Loop-50 tests a radically simpler recurrence design than Loop30 and ProbeLoop-50M: **pure shared-core depth recurrence with zero gates, zero hybrid attention, and standard causal FlashAttention**, trained from scratch with a **1→1/2→2 pass curriculum** on a **49.16M** backbone at `1,024` context.

The new **Lua + PrOntoQA** data mix lets us answer four concrete questions in **~1.5–1.8 hours per run** on `popos`:

1. **Does 2-pass recurrence beat an equal-compute 8-block control (`ctrl_nonlooped`, 49.16M params)?**
   - Compared at **equal FLOPs (`425.2 PF`)**, **equal GPU-hours**, and **equal tokens (`1.0B`)** across all 5 held-out validation domains.
2. **Does Pass 2 unlock genuine multi-hop logical deduction on counterfactual PrOntoQA?**
   - Evaluated on sealed PrOntoQA pairs (`3,000` dev, `6,000` in-range 1–3 hop test, **`4,000` unseen 4–5 hop OOD depth test**) where bag-of-words and rule-frequency shortcuts score **`0%`** on complete pairs!
   - Tested in **both** `<|direct|>` mode (zero CoT — pure latent multi-hop reasoning inside 8 vs. 14 blocks!) and `<|reason|>` mode (explicit proof verified by [`shared/posttrain/verifiers/prontoqa.py`](shared/posttrain/verifiers/prontoqa.py)).
3. **Does adding `lua_corpus/` during pretraining produce real Lua 5.4 fluency before SFT?**
   - Measured via held-out Lua NLL and zero-shot/post-trained performance on [LUA_SFT_PLAN.md](LUA_SFT_PLAN.md) (`lua.wasm` verifier).
4. **How much does Pass 2 help the *same* checkpoint at test time?**
   - At `250M`, `500M`, and `1B` tokens, evaluate the identical Loop-50 weights in **1-pass (8 blocks)** vs **2-pass (14 blocks)** (plus **3-pass (20 blocks)** OOD test-time depth extrapolation!).

---

## 2. Exact Architecture & Parameter Accounting (`models/loop50/`)

### 2.1 Exact Parameter Count (`49,162,880` Params)

| Component | Shape / Spec | Distinct Params |
| --- | --- | ---: |
| Tied Embedding / LM Head | `16,384 × 640` | `10,485,760` |
| Attention projections (per block, bias-free) | `Q, K, V, O: 4 × (640 × 640)` (`10Q / 10KV`, `d_head = 64`, MHA) | `1,638,400` |
| SwiGLU MLP (per block, bias-free) | `W_gate, W_up, W_down: 3 × (640 × 1,664)` | `3,194,880` |
| Pre-RMSNorm scales (per block) | `2 × 640` (`eps = 1e-6`) | `1,280` |
| **8 Distinct Blocks Subtotal** | `8 × 4,834,560` (`1 stem + 6 shared core + 1 output`) | **`38,676,480`** |
| Final RMSNorm | `640` | `640` |
| **Total (Loop-50 & Non-Looped Control)** | | **`49,162,880`** |

- **Initialization:** Normal `std = 0.02` on all weight matrices; scale attention `W_o` and MLP `W_down` by **`1 / sqrt(28)`** (`2 × 14` max executed residual branches). RMSNorm scales initialized to `1.0`.
- **Recurrence Mechanics:**
  - `h = stem_block(tok_emb(x))` (1 block)
  - For `p in range(n_passes)` (`n_passes ∈ {1, 2}` during training; `{1, 2, 3}` at eval):
    - Run `core_blocks[0..5]` sequentially on `h` with **fixed RoPE token positions `0..T-1`** and standard causal FlashAttention (`F.scaled_dot_product_attention(..., is_causal=True)`).
    - Core block weights **and** RMSNorm scales are shared across passes (no gates, no hybrid local/global KV).
  - `h = final_norm(output_block(h))` (1 block) → tied LM head.
- **KV Caching (`Loop50KVCache`):**
  - Disabled during training (`cache=None`).
  - During inference/decoding, each **logical executed layer** gets its own independent KV buffer: `1 + 6 * n_passes + 1` banks (`8` banks for 1-pass, `14` banks for 2-pass) of shape `[B, 10, max_seq_len, 64]`.
  - Exact `B=1, T=1,024` BF16 KV cache footprint:
    - 1-pass (`8` banks): **`20.0 MiB`**
    - 2-pass (`14` banks): **`35.0 MiB`**

### 2.2 Exact FLOPs & RTX 5070 Ti Wall-Clock Budget (`T = 1,024`)

Because Loop-50 uses **standard causal FlashAttention** on every block (no `flex_attention` penalty like Loop30!) and `T = 1,024` (4× lower attention cost/token than `T = 4,096`), Blackwell Tensor Core utilization will be very high:

| Execution Mode | Active Matmuls (`6N`) | Causal Attn (`6TD`/layer) | Total (`T=1,024`) |
| --- | ---: | ---: | ---: |
| **1-Pass (`8` blocks)** | `294.91 MF/tok` | `31.46 MF/tok` (8 layers) | **`326.37 MF/tok`** |
| **2-Pass (`14` blocks)** | `468.91 MF/tok` | `55.05 MF/tok` (14 layers) | **`523.96 MF/tok`** |
| **Loop-50 Curriculum Avg (`11.0` blocks)** | `381.91 MF/tok` | `43.25 MF/tok` (11 layers) | **`425.16 MF/tok`** |

| Run | Mode / Curriculum | Tokens / Updates (`65,536` tok/upd) | Total FLOPs | Est. Time @ `65 TF/s` | Est. Time @ `75 TF/s` |
| --- | --- | ---: | ---: | ---: | ---: |
| **10% Pilot (`pilot_gecko50_100M`)** | `10M` 1p → `80M` 1p/2p → `10M` 2p | `100M` / `1,526` | `42.5 PF` | **`~10.9 min`** | **`~9.4 min`** |
| **10% Pilot Control (`pilot_gecko50_ctrl_130M`)** | Fixed 1-pass (8 blocks) | `130.3M` / `1,988` | `42.5 PF` | **`~10.9 min`** | **`~9.4 min`** |
| **Full Gecko-50M (`gecko50_1B`)** | `100M` 1p → `800M` 1p/2p → `100M` 2p | `1,000M` / `15,259` | **`425.2 PF`** | **`~109 min` (1.8 hr)** | **`~94 min` (1.6 hr)** |
| **Full FLOP-Matched Control (`gecko50_ctrl_1.3B`)** | Fixed 1-pass (8 blocks, ckpt at `1B` too) | `1,302.7M` / `19,878` | **`425.2 PF`** | **`~109 min` (1.8 hr)** | **`~94 min` (1.6 hr)** |

---

## 3. New 5-Domain Data Mix (`loop50_shards/`) & 16,384-Vocab Tokenizer

### 3.1 New 16,384-Vocab Byte-Level BPE Tokenizer (`loop50_tokenizer/`)
- Trained **strictly on training splits** of the 5-domain Loop-50 mix (never on val/dev/test splits!) via `scripts/train_tokenizer.py --vocab-size 16384`.
- **Single-digit isolation** (`[0-9]` split into individual digits) preserved for arithmetic, pointer chasing, and Lua indexing.
- **Canonical special tokens aligned with PrOntoQA & post-training** (matching [`docs/model_concepts/latent50_config.json`](docs/model_concepts/latent50_config.json#L65-L76) IDs `0..10`):
  - `0: <|pad|>`, `1: <|bos|>`, `2: <|eos|>`, `3: <|user|>`, `4: <|assistant|>`, `5: <|reason|>`, `6: <|direct|>`, `7: <think>`, `8: </think>`, `9: <answer>`, `10: </answer>`.
  - This lets `data/prontoqa/100k_v1/` (`reason.jsonl` + `direct.jsonl`) pack with **single-token control markers** (zero wasted tokens splitting `<think>` or `<|assistant|>`!).

### 3.2 Exact 5-Domain Pretraining Mixture (`64 × 1,024 = 65,536` tok/update)

`shared/data.py::MultiDomainDataLoader` already supports arbitrary N-domain stratified mixing via `_largest_remainder_counts`, guaranteeing every 64-sequence global batch has the **exact** domain composition below:

| Domain | Share | Seqs / 64-Seq Batch | Tokens in `1.0B` Run | Exact Sources (`popos:~/Projects/trainingdata/`) | Est. Epochs in `1B` | Held-Out Val Split |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| **`prose`** | **54.7%** | `35` | `547M` | FineWeb-Edu (`english_prose/train/fineweb_edu_000..001.jsonl.zst`) | `< 0.5×` | `english_prose/val/` (`5M` tok) |
| **`code`** | **20.3%** | `13` | `203M` | `proof-pile-2/algebraic-stack` (~150M) + `hula_custom/code_corpus/` Track B (~53M; Track A `holdout_native` strictly excluded!) | `≤ 1.0×` | Held-out `algebraic-stack` val (`5M` tok) |
| **`lua`** | **4.7%** | `3` | `47M` | `lua_corpus/code_corpus/lua_oss_000.jsonl.zst` (~8.4M, 27 MIT/Apache-2.0 repos) + `docs_corpus/lua_docs_000.jsonl.zst` (~1.4M) + optional `luatos_iot_000.jsonl.zst` capped at ≤15% of Lua slice | `~4.0–4.7×` *(sweet spot: strong Lua fluency without memorization)* | Hold out 5% of complete Lua docs (2 full repos or 5% doc split, never in train!) |
| **`math_synth`** | **14.1%** | `9` | `141M` | `proof-pile-2/open-web-math` (~94M / 6 seqs — real step-by-step math solutions) + `hula-synth` arithmetic / state-tracking / pointer-chasing (~47M / 3 seqs) | `< 0.5×` | Held-out `open-web-math` val + `loop30_synth/eval/{val_id,val_ood,pointer_grid}.jsonl` |
| **`prontoqa`** | **6.25%** | `4` | `62.5M` | `data/prontoqa/100k_v1/full/` **train split ONLY** (`100,000` prompts = `50,000` counterfactual pairs, 1–3 hops, `220,000` verified deductions), packed as **75% `<|reason|>` (`reason.jsonl`) + 25% `<|direct|>` (`direct.jsonl`)** | `~4.2×` *(~15M unique tokens; clean multi-hop acquisition)* | **Strictly sealed:** `dev` (`3,000`), `test_in_range` (`6,000`, 1–3 hops), `test_depth` (`4,000`, **4–5 hops OOD**) |
| **Total** | **100%** | **`64`** | **`1,000M`** | **`loop50_shards/`** (`uint16` memory-mapped `.bin` shards) | — | Per-domain val loss + exact-match suites |

### 3.3 Why This Mix Works (And Critical Anti-Overfitting / Decontamination Rules)
1. **Generate `data/prontoqa/100k_v1/full` first** (`uv run scripts/generate_prontoqa.py --stage full` + `python3 -m shared.posttrain.verifiers.prontoqa data/prontoqa/100k_v1/full`, then upload `full/` to `popos:~/Projects/trainingdata/prontoqa_100k_v1/`).
   - **Never pack `dev/`, `test_in_range/`, or `test_depth/` into `loop50_shards/prontoqa/train/`!**
   - Notice why mixing **75% `<|reason|>` + 25% `<|direct|>`** is huge for Loop-50: `<|reason|>` teaches explicit Modus Ponens deduction chains, while `<|direct|>` forces the model to perform multi-hop deduction **silently across Pass 1 → Pass 2** inside its hidden state!
2. **Whole-document holdout for `lua`:** Before packing `lua_corpus/` into `loop50_shards/lua/train/`, carve out a deterministic `5%` whole-document validation split (`loop50_shards/lua/val/`, e.g. hash of `repo + rel_path` mod 20 == 0, or reserving 2 complete smaller repos such as `Penlight` + `lua-http` as zero-overlap Lua val) and keep `data/lua_sft/` evaluation prompts 100% separate.
3. **Why `4.7%` Lua (`~47M` tok) and `6.25%` PrOntoQA (`~62.5M` tok) rather than `20%` each:**
   - Unique Lua corpus is `~10–12M` tokens and unique PrOntoQA 100K is `~15M` tokens. Capping them at **~4–4.5 epochs** in a 1B run prevents memorization collapse while giving **massive** domain fluency (versus `0%` Lua and `0%` PrOntoQA in Loop30!).
   - Meanwhile `prose` (`55%`) + `code` (`20%`) + `open-web-math` (`9.4%`) keep `~84%` of tokens completely non-repeating general English/code/math.

---

## 4. Training Recipe, Pass Curriculum & Memory Acceptance Gate

### 4.1 Optimization & Curriculum (`models/loop50/train.py`)
- **Pass-count curriculum (exact `loop50_concept.md` spec):**
  - `0 .. 100M` tokens (`steps 0..1,525`): **`n_passes = 1`** (fast stabilization of embeddings, stem, core, and output).
  - `100M .. 900M` tokens (`steps 1,526..13,732`): **`n_passes ~ Uniform({1, 2})`** sampled **once per optimizer update** (all microbatches in a step use the same `n_passes`, so `torch.compile` caches only 2 static graphs with zero recompilations!).
  - `900M .. 1,000M` tokens (`steps 13,733..15,258`): **`n_passes = 2`** (final specialization at full 14-block depth).
- **Optimizer:** Fused `AdamW(lr=3e-4, betas=(0.9, 0.95), eps=1e-8)`, `weight_decay=0.1` on 2D+ matrices, `0.0` on norms/embeddings, `grad_clip=1.0`, `500`-step linear warmup, cosine decay to `3e-5` (`min_lr_ratio = 0.10`).
- **Precision:** BF16 autocast (`torch.amp.autocast("cuda", dtype=torch.bfloat16)`) with FP32 master weights, gradients, and AdamW moments; FlashAttention causal SDPA.
- **Checkpointing:** Save at `250M`, `500M`, `750M`, `1,000M` tokens (plus `1,302.7M` for FLOP-matched control) using `shared/optim.py::save_checkpoint` (`arch="gecko50"`).

### 4.2 Mandatory Pre-Run Memory & Throughput Benchmark Gate (`models/loop50/bench.py`)
Per `loop50_concept.md`, **before launching any long run**, run 20 complete **2-pass optimizer updates** (including grad accumulation + AdamW moment allocation) across `micro_batch_size ∈ {2, 4, 8, 16}` (effective batch fixed at `65,536` tokens = `64 × 1,024`):
- **Pass bar:** `peak_reserved <= 12.0 GiB` AND `free_device_mem >= 2.0 GiB` (verified both eager and `torch.compile`).
- Select the **fastest passing microbatch** (expect `B_micro = 8` or `16` to pass easily without activation checkpointing at `T=1,024`, achieving ~`65–80 TF/s`; if `B_micro >= 4` ever approaches `12 GiB`, enable per-block `use_reentrant=False` checkpointing).
- Record exact `tok/s` and projected `1B-token hours = 277,778 / tok_per_sec` before committing to the full 1B run.

---

## 5. Evaluation Suite & Dashboard Diagnostics

### 5.1 Multi-Pass Evaluation Matrix (At `250M`, `500M`, `1B` Tokens)
Every Loop-50 checkpoint is evaluated in **3 inference modes** (zero extra training) against the non-looped 8-block control:
- `n_passes = 1` (8 blocks)
- `n_passes = 2` (14 blocks — trained depth)
- `n_passes = 3` (20 blocks — **test-time depth extrapolation!**)

| Benchmark | What It Measures | Key Metric |
| --- | --- | --- |
| **5-Domain Held-Out Val NLL** | `prose`, `code`, `lua`, `math_synth`, `prontoqa` | Exact nats/token (overall + per-domain) |
| **PrOntoQA Counterfactual Pairs** *(Flagship!)* | `dev` (`3,000`), `test_in_range` (`6,000`, 1–3 hops), **`test_depth` (`4,000`, 4–5 hops OOD)** in both `<|direct|>` and `<|reason|>` modes | **Complete-pair accuracy** (both members flipped correctly!), single-prompt accuracy, and proof validity via `shared/posttrain/verifiers/prontoqa.py` |
| **Algorithmic & 2D Pointer Grid** | `loop30_synth/eval/{val_id,val_ood,pointer_grid}.jsonl` (filtered to prompts `≤ 960` tokens for `T=1,024`) | Exact match by task & hop depth (`2–10` hops) |
| **Lua Pre-SFT Fluency** | Held-out `lua` val NLL + zero-shot/few-shot Lua completion on pilot prompts (`lua.wasm`) | Lua NLL + syntax/pass rate |
| **Inference Latency & KV Footprint** | `B=1` prefill + 128-token decode (`1-pass` vs `2-pass` vs `ctrl`) | `ms/tok`, `tok/s`, KV MiB |
| **Frozen Quick / Mid Note** | Note: [`shared/evaluation/runner.py`](shared/evaluation/runner.py#L36) currently enforces `max_seq_len >= 4096` and `loop30_tokenizer`. Add a `--max-context 1024` / tokenizer-override option (or dedicated `loop50` eval runner) so Loop-50 can also run the Quick code/prose/reasoning items that fit in `1,024` tokens! | Prose/code NLL + Python pass@1 |

### 5.2 Gecko-50M Live Dashboard Telemetry (`runs/gecko50/<run>/metrics.jsonl`)
Extends `shared/dashboard.py` cleanly for `arch == "gecko50"`:
- Standard panels: loss vs FLOPs / tokens / step, 5-domain val loss curves (`prose`, `code`, `lua`, `math_synth`, `prontoqa`), GPU utilization / VRAM / TFLOPs, grad norms (`embed`, `stem`, `core`, `output`).
- **Loop-50 hero metrics (logged on 2-pass steps):**
  - Active `n_passes` per step & cumulative FLOPs (exact `326.37` vs `523.96 MF/tok` accounting).
  - **Pass-2 hidden-state refinement:** `p2_rel_delta = RMS(h_p2 - h_p1) / RMS(h_p1)` and `p2_cosine = cos(h_p1, h_p2)` (verifies Pass 2 is actively transforming representations rather than converging to identity!).
  - **1-pass vs 2-pass val loss gap** (`val_loss_p2 - val_loss_p1`) tracked over training!

---

## 6. Codebase Architecture (`models/gecko50/`)

Follows the exact multi-model pattern established by `models/loop30/` and `models/probeloop50/`:

```text
models/gecko50/
├── __init__.py
├── config.py        # Gecko50ModelConfig (exact 49,162,880 params, FLOPs, curriculum), Gecko50TrainConfig
├── model.py         # Gecko50Transformer (ARCH="gecko50", Gecko50KVCache, forward_hidden, posttrain hooks)
├── train.py         # Entry: uv run python -m models.gecko50.train (--mode gecko50 | ctrl_nonlooped, --pilot-scale)
├── eval.py          # Multi-pass (1p/2p/3p) 5-domain val + PrOntoQA paired eval + pointer/synth eval
├── bench.py         # Mandatory 20-update 2-pass VRAM/throughput sweep (B_micro ∈ {2,4,8,16}) + decode bench
├── kernels/         # Optional custom CUDA/Triton kernels (inherits shared/kernels/ rmsnorm/swiglu/rope/ce)
└── tests/
    ├── test_param_count.py   # Exact 49,162,880 params, init std 0.02 / sqrt(28), weight-decay groups
    ├── test_causality.py     # Strict causality j <= t across 1-pass, 2-pass, and 3-pass
    ├── test_kv_cache.py      # Full-sequence vs prefill+decode parity for 1-pass and 2-pass caches
    └── test_curriculum.py    # Exact 100M 1p / 800M 50-50 / 100M 2p schedule & FLOP accounting
```

Also register `arch == "gecko50"` in:
- [`models/__init__.py`](models/__init__.py) (`detect_arch` + `load_model_from_ckpt`) — automatically unlocks the entire [`shared/posttrain/`](POST_TRAINING_PLAN.md) pipeline (SFT, RFT, RLOO, DPO) for Gecko-50M!
- [`shared/dashboard.py`](shared/dashboard.py) — add `gecko50` arch badge + Pass-2 refinement & 1p-vs-2p val gap panel.

---

## 7. Phased Execution Roadmap

### Phase 1 — Generate Full PrOntoQA 100K & Build Loop-50 5-Domain Shards (`~20–30 min`)
1. Generate & verify the full `100,000`-prompt PrOntoQA dataset locally (or on `popos`):
   ```bash
   uv run scripts/generate_prontoqa.py --stage full
   python3 -m shared.posttrain.verifiers.prontoqa data/prontoqa/100k_v1/full
   rsync -avh data/prontoqa/100k_v1/full/ popos:~/Projects/trainingdata/prontoqa_100k_v1/
   ```
2. Train `16,384`-vocab byte-level BPE tokenizer (`loop50_tokenizer/tokenizer.json`) on training splits only, with reserved special tokens `0..10` (`<|pad|>.. </answer>`) and single-digit isolation; verify 100% lossless round-trip on Lua, Python, English, and PrOntoQA.
3. Pack `popos:~/Projects/trainingdata/loop50_shards/` (`prose`, `code`, `lua`, `math_synth`, `prontoqa` — train + held-out val splits) using `crates/hula-pack` (extending/wrapping it for `prontoqa` `reason.jsonl`/`direct.jsonl` and `lua` 95/5 whole-doc split).

### Phase 2 — Implement `models/gecko50/` & Pass Unit Tests (`~1–1.5 hr`)
1. Implement `config.py`, `model.py`, `train.py`, `eval.py`, `bench.py`, and register `gecko50` in `models/__init__.py` and `shared/dashboard.py`.
2. Pass all 4 unit test files (`pytest models/gecko50/tests/ -v`): exact `49,162,880` params, causality across 1/2/3 passes, KV cache parity, and curriculum/FLOP math.
3. Sync to `popos` and run the **mandatory `bench.py` 20-update 2-pass VRAM/throughput gate** (`≤ 12 GiB` reserved, `≥ 2 GiB` free, pick fastest `B_micro`, compare eager vs `torch.compile`).

### Phase 3 — 10% Pilot Run (`~20 min` Total on `popos`)
1. Run `pilot_gecko50_100M` (`100M` tok, `~10 min`) and FLOP-matched `pilot_gecko50_ctrl_130M` (`130.3M` tok, `~10 min`).
2. Verify on the live dashboard: smooth 5-domain loss curves, healthy `p2_rel_delta`, positive 2-pass vs 1-pass gain on PrOntoQA `dev` pairs, zero NaNs or VRAM spikes.

### Phase 4 — Full `1B` Gecko-50M vs `1.3B` FLOP-Matched Control (`~3.2–3.6 hr` Total on `popos`)
1. Train `gecko50_1B` (`1.0B` tok, `425.2 PF`, `~1.6–1.8 hr`) saving snapshots at `250M`, `500M`, `750M`, `1B`.
2. Train `gecko50_ctrl_1.3B` (`1.303B` tok, `425.2 PF`, `~1.6–1.8 hr`) saving snapshots at `250M`, `500M`, `1B`, `1.303B`.
3. Run the full multi-pass evaluation matrix (1-pass vs 2-pass vs 3-pass vs control on 5-domain val, sealed PrOntoQA `test_in_range` & **4–5 hop `test_depth`** in both `<|direct|>` and `<|reason|>`, pointer grid, and Lua fluency) and write `docs/model_concepts/gecko50_results.md`.
4. **Go/No-Go Decision:** Extend to `2B` tokens (or proceed directly into [`POST_TRAINING_PLAN.md`](POST_TRAINING_PLAN.md) Lua+Assistant SFT & RLOO!) if 2-pass Loop-50 beats the equal-compute non-looped control on PrOntoQA paired accuracy, OOD 4–5 hop depth, or held-out loss.
