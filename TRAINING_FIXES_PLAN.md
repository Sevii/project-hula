# Project Hula — Training Infrastructure Fixes & Pre-Training Upgrade Plan

> **Version:** 0.2 (incorporating Astra's repository audit & review)  
> **Purpose:** Fix the concrete data-packing, attention-isolation, gradient-dilution, normalization, and resume bottlenecks uncovered across `Loop30`, `ProbeLoop-50M`, `Gecko-50M`, and `Shrew-16M`, establishing a clean AdamW baseline before layering on Muon, EMA, and difficulty focusing for **Trapdoor Spider (`trapdoor24`)** and future Hula models.  
> **Target hardware:** `popos` — RTX 5070 Ti (`16 GB` VRAM, Blackwell `sm_120`, CUDA `13.2`), Ryzen 9 9950X.  
> **Compatibility invariant:** Every change in `shared/` and `crates/` remains **100% opt-in and backward-compatible** with existing `loop30`, `probeloop50`, `gecko50`, and `shrew16` checkpoints, shard manifests, and pytest suites.

---

## 1. Audit of Current Training Issues in Project Hula

Auditing `crates/hula-pack/src/main.rs`, `crates/hula-synth/src/main.rs`, `scripts/generate_prontoqa.py`, `shared/data.py`, `shared/blocks.py`, `shared/optim.py`, and `models/shrew16/train.py` exposes **8 concrete training bottlenecks** (with calibrated measurements against `loop30_tokenizer` and the existing PrOntoQA corpus):

| # | Location | Concrete Issue | Measured Evidence / Risk |
| --- | --- | --- | --- |
| **1** | `crates/hula-pack/src/main.rs`, `shared/data.py` | **Continuous stream slicing chops short puzzles across `T` boundaries.** `DomainShardStream` reads flat `block_id * seq_len` slices; `~4–6%` of 84-token PrOntoQA / Lua puzzles get sliced across block seams. | Produces unanswerable headless `Answer: True` fragments—amplified sharply once answer tokens are upweighted. |
| **2** | `shared/blocks.py`, `models/*/model.py` | **No intra-document attention isolation AND unmasked `<\|eos\|> → next_doc` loss transitions.** Packed sequences hold `~24` independent puzzles under dense `SDPA(is_causal=True)`. | Earlier puzzles leak into later Content-NoPE queries, AND the final `<\|eos\|>` of Puzzle `k` is still penalized for failing to predict the opening token of unrelated Puzzle `k+1`. |
| **3** | `shared/data.py`, `models/*/train.py` | **Severe gradient dilution on direct-answer tasks, plus microbatch-local loss normalization.** On `100k` tokenized PrOntoQA prompts (`loop30_tokenizer`, mean `83.65` tok; `" True"`/`" False"` = `2` tok + `1` EOS), uniform CE gives answer+EOS only **`3.59%`** of loss weight. Furthermore, averaging per-microbatch losses equally breaks gradient invariance under heterogeneous token weights and padding. | Reasoning answer tokens are drowned out by prompt filler, and naive microbatch averaging makes gradients depend on sequence grouping. |
| **4** | `shared/data.py` | **No counterfactual twin-pair batching.** Independent block shuffling splits rule-flipped PrOntoQA twins across different steps. | Permits label-prior drift (`74.5%` letter-A bias measured in `docs/reviews/math_lua_quality.md`). |
| **5** | `shared/data.py`, `shared/optim.py` | **Static loader offsets & step-based schedules break under dynamic curricula.** `MultiDomainDataLoader` reconstructs offsets assuming fixed domain mix and batch size; step-based WSD misses token milestones under batch-size warmup (`80%` of steps occurs at `~740M` tokens instead of `800M`!). | Makes mid-run resume non-deterministic and misaligns cooldown boundaries. |
| **6** | `crates/hula-synth/src/main.rs` | **Existing synth generator discards prompt/answer boundaries.** Line 850 concatenates `format!("{} {}", prompt, answer)` into `"text"`, losing exact answer spans before packing. | Cannot emit exact answer role masks without structured output from the generator. |
| **7** | `scripts/generate_prontoqa.py` | **1-hop family capacity ceiling (`19,000` unreserved families) & missing `lua_exec` generator.** Under the current fictional vocabulary (`31,635` total 1-hop families = `6,409` dev + `6,226` test + **`19,000` train**), requesting `75,000` unique 1-hop pairs is impossible; and no procedural Lua 5.4 execution generator exists yet. | Naive `500k` generation fails on 1-hop exhaustion; `100k` PrOntoQA repeats `~14×` in a `125M` slice. |
| **8** | `shared/optim.py`, `models/*/train.py` | **Cosine-to-10% + AdamW only.** No token-driven WSD (`ckpt_stable.pt`), no decay-tail EMA, no Z-loss, and no batched-expert Muon option. | Limits cooldown experimentation and leaves optimizer/schedule hypotheses untested. |

---

## 2. Disciplined Delivery Order (Foundation First, Optimizers Second)

Per review discipline, **build and validate the training-signal foundation under a clean AdamW baseline first (Phases 1–4)** before introducing Muon, EMA, and difficulty focusing (Phase 5):

1. **Foundation (`Phases 1–4`, AdamW baseline):** Whole-puzzle `binpack` + 4-role sidecars + lockstep twin packing (`97.9%` measured packing utilization on PrOntoQA) → `[B, 1, T, T]` intra-doc isolation + EOS-transition loss masking → global-step weighted loss normalization + deterministic full-state resume + token-driven WSD → scalable PrOntoQA & verified Rust `lua_exec` / structured `hula-synth`.
2. **Cumulative Signal Ablation (`Pilots A → E`, AdamW):** Isolate each signal fix one variable at a time.
3. **Optimizer & Advanced Tricks (`Phase 5` + `Pilots F → G`):** Layer on per-expert `MuonAdamW`, decay-tail `ModelEMA`, lane-width sweep (`K ∈ {1, 2, 4}`), and stopgrad difficulty focusing on top of the verified AdamW signal baseline.

*(All projected gains—Muon's `1.3–1.6×` efficiency, attention-isolation reasoning lift, and exact label-bias cancellation—are treated strictly as **hypotheses to be confirmed experimentally** in Pilots A–G.)*

---

## 3. Phased Implementation Plan

### Phase 1 — Whole-Puzzle Bin-Packing, 4-Role Sidecars & Lockstep Twin Packing (`crates/hula-pack`)

**Files:** `crates/hula-pack/src/main.rs` (plus Rust unit tests).

1. **Add `--pack-mode stream|binpack` (default `stream` for 100% backward compatibility):**
   - `stream`: unchanged legacy flat `uint16` stream for `prose`, `code`, `science`, `lua_oss`.
   - `binpack`: requires `--block-size <T>` (e.g. `2048`) and `--pad-token <str>` (default `<|pad|>`). Packs complete documents into fixed blocks of exact stride **`block_size + 1`** (`2,049` tokens, so `x = block[:-1]` and `y = block[1:]` both have exact length `T = 2,048`). When the next document does not fit, pads the tail with `pad_id` and flushes. Logs `dropped_too_long` for any document `> block_size`.
2. **Add 4-Role `uint8` Sidecar (`.role.bin`) Separating Answer Body from `<|eos|>`:**
   - Accept legacy `{"text": "..."}` OR structured `{"prompt": "...", "answer": "..."}` JSON lines.
   - For structured rows, tokenize **`full = prompt + answer`** as a single plain-text string (preserving exact plain-text BPE merges—zero special tokens injected!), use HuggingFace `tokenizers` character offsets to locate the exact start of `answer`, and assign **4 distinct `uint8` roles**:
     - `0`: `<|pad|>` tail tokens (**weight `0.0`**)
     - `1`: prompt / normal LM tokens (**weight `w_prompt`**, e.g. `0.25` on reasoning domains, `1.0` on prose/code/science/lua_oss)
     - `2`: **answer body tokens ONLY** (e.g. the 2 tokens of `" True"` / `" False"`, **weight `w_answer`**, calibrated default **`6.0`**; pilot `6.0` vs `16.0`)
     - `3`: **trailing `<|eos|>` after an answer** (**weight `w_eos`**, default **`1.0`**—kept separate from `role = 2` so easy EOS prediction cannot dominate answer gradients!)
   - Note calibrated loss-weight shares measured on `100k` tokenized PrOntoQA (`loop30_tokenizer`, mean `83.65` tok; 2 answer tokens + 1 EOS):
     - `1.0 / 1.0` (uniform): `3.59%` answer+EOS share
     - `0.25 / 4.0`: `37.3%`
     - **`0.25 / 6.0`**: **`47.2%`** (with `w_eos = 1.0`, answer-body share is `~37%` and EOS is `~3%`—cleanly balanced without drowning prompt parsing!)
     - `0.25 / 16.0`: `70.4%` (tested as an ablation in Pilot D)
   - Write parallel `<domain>_0000.role.bin` when `--emit-roles` is set; record `"pack_mode"`, `"block_stride"`, `"pad_id"`, `"eos_id"`, and `"has_roles": true` in `manifest.json`.
3. **Add Lockstep Twin-Pair Bin-Packing (`--paired-mode`):**
   - Reads `{"pair_id": "...", "a": {"prompt": ..., "answer": ...}, "b": {"prompt": ..., "answer": ...}}` and writes lockstep `twin_a/` and `twin_b/` directories (measured `~97.9%` token packing utilization on existing PrOntoQA!).
   - Appends `(a, b)` only if **both** fit in `(buf_a, buf_b)`; otherwise pads and flushes **both** simultaneously so `twin_a` block `i` and `twin_b` block `i` hold the exact same pairs.

**Phase 1 Acceptance Tests (`cargo test -p hula-pack`):**
- `stream` mode matches legacy `.bin` and `manifest.json` byte-for-byte.
- `binpack` produces zero truncated documents, exact `block_stride = T + 1` alignment, exact plain-text round-trip `decode(doc) == prompt + answer`, and exact 4-role labeling (`0/1/2/3`).
- `paired-mode` guarantees `twin_a.num_blocks == twin_b.num_blocks` and exact 1-to-1 pair lockstep.

---

### Phase 2 — Dataloader, Global-Step Weighted Loss & Atomic Deterministic Resume (`shared/data.py`, `shared/optim.py`)

**Files:** `shared/data.py`, `shared/optim.py`, `tests/test_shared_data.py` (new).

1. **Extend `DomainShardStream` & Add `PairedDomainShardStream` (`shared/data.py`):**
   - Read optional `pack_mode`, `block_stride`, `pad_id`, `eos_id`, and `has_roles` from `manifest.json` (legacy `stream` manifests default transparently).
   - Return `(x, y, target_roles)` via `next_sequence_with_roles()`, keeping legacy `next_sequence()` unchanged.
   - `PairedDomainShardStream` wraps `twin_a/` and `twin_b/` under one shared `block_perm` and `block_cursor`, placing Twin A and Twin B in **adjacent rows `(2j, 2j+1)` of the exact same microbatch** (never the same sequence context!).
   - **Mask `<|eos|> → next_doc` transitions:** Whenever `pack_mode == "binpack"` (or `mask_eos_transitions=True`), set target weight to **`0.0` at every position `t` where `x[t] == eos_id`**, so Puzzle `k`'s `<|eos|>` is never trained to predict the opening token of unrelated Puzzle `k+1` (while `y[t-1] == eos_id` still trains EOS prediction at `role = 3`!).
   - **Unweighted validation invariant:** `domain_val_batches()` and `evaluate_val_losses()` **always** evaluate unweighted `1.0` CE over valid non-pad, non-transition tokens (ignoring `pad_id` and `x[t] == eos_id` in `binpack` val).
2. **Global-Step Weighted Loss Normalization (Matching `shared/posttrain/sft.py` L318):**
   - Add `MultiDomainDataLoader.next_step_batch(grad_accum_steps, ...)` which fetches all `grad_accum_steps` microbatches for one optimizer step and computes `global_weight_sum = sum(mb.token_weights.sum() for mb in step_mbs)` across the entire global step!
   - In training, each microbatch computes `mb_weighted_ce_sum` (`reduction="sum"`) and calls `(mb_weighted_ce_sum / global_weight_sum).backward()` (plus `z_loss_sum / global_valid_tokens`).
   - Eliminates microbatch-grouping gradient bias completely under heterogeneous `(0.0, 0.25, 6.0, 1.0)` token weights and variable `<|pad|>` tails!
   - Log **measured per-role loss & gradient contribution** (prompt vs. answer body vs. EOS) in diagnostics so actual gradient shares are measured rather than assumed from loss weights.
3. **Token-Driven WSD Schedule & Atomic Full-State Resume (`shared/data.py`, `shared/optim.py`):**
   - Implement `wsd_lr_at_tokens(tokens_seen, warmup_tokens, stable_end_tokens, total_tokens, peak_lr, min_lr_ratio=0.01, decay_shape="1-sqrt")`—driven strictly by **cumulative tokens** so batch-size warmup (`32k → 65k`) hits the exact `800M`-token plateau boundary (not `~740M`!).
   - Add `loader.state_dict()` / `loader.load_state_dict()` plus dynamic hooks (`set_domain_weights`, `set_global_batch_seqs`, `switch_domain_split`).
   - Upgrade `save_checkpoint` / `load_checkpoint` to atomically persist:
     - Per-domain `block_cursor`, active split (`train_easy` vs `train`), `domain_weights`, `global_batch_seqs`, loader RNG state, and queue buffer;
     - Stochastic loop-depth RNG state (`pass_rng`);
     - `torch` CPU/CUDA RNG state;
     - Current curriculum phase, `tokens_seen`, `step`, `cumulative_flops`;
     - Optimizer state (`AdamW` or `MuonAdamW`) and optional `ModelEMA` state.
   - Standardize saving **`ckpt_stable.pt`** at `stable_end_tokens` (`800M` tokens).

**Phase 2 Acceptance Tests (`pytest tests/test_shared_data.py`):**
- **Gradient parity test (mandatory):** One full batch of size `B_global` vs. `4` accumulated microbatches of size `B_global // 4` with heterogeneous `(0.0, 0.25, 6.0, 1.0)` weights and variable padding match in FP32 gradients to `< 1e-5`!
- **EOS-transition mask test:** Every position `t` with `x[t] == eos_id` has exact `0.0` loss weight while `y[t-1] == eos_id` retains `w_eos = 1.0`.
- **Twin-pairing test:** Twin A / Twin B always occupy adjacent rows in the same microbatch across 100 steps and never share a sequence row.
- **Deterministic mid-run resume test (mandatory):** Checkpoint right across a batch-size (`32k → 65k`) and domain-weight transition; resume and assert bit-for-bit identical next 10 microbatches, LR values, and parameter norms!

---

### Phase 3 — Intra-Document Attention Masking (`[B, 1, T, T]` Safe) & Weighted CE/Z-Loss (`shared/blocks.py`, `shared/optim.py`)

**Files:** `shared/blocks.py`, `shared/optim.py`, `tests/test_intra_doc_mask.py` (new).

1. **Intra-Document Causal Attention Mask (`shared/blocks.py`):**
   - `compute_doc_ids(input_ids: torch.Tensor, eos_id: int) -> torch.Tensor`:
     - `is_eos = (input_ids == eos_id).long()`
     - `doc_ids = is_eos.cumsum(dim=-1) - is_eos` (so `<|eos|>` stays at the end of its own document, and the token immediately following `<|eos|>` starts `doc_id + 1`).
   - **Dense boolean SDPA fallback (exact 4D shape `[B, 1, T, T]`!):**
     ```python
     same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]        # [B, T, T]
     causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=doc_ids.device))
     attn_mask = (same_doc & causal)[:, None, :, :]               # [B, 1, T, T] — broadcasts cleanly over ALL H heads!
     ```
   - **Blackwell `flex_attention` `BlockMask` fast path:** Built **once per microbatch** via `create_block_mask` (`(doc_ids[b, q_idx] == doc_ids[b, kv_idx]) & (q_idx >= kv_idx)`) and reused across every layer/loop in that microbatch.
   - Benchmark `flex_attention` + `torch.compile` on `popos` (`RTX 5070 Ti`, `T = 2,048`, `B = 4`, `8Q/4KV`) against dense `SDPA(is_causal=True)` to verify `<= 1.05×` step time.
2. **Weighted CE Sum + FP32 Output Z-Loss (`shared/optim.py`):**
   - `weighted_cross_entropy_sum_and_z_loss(logits, targets, token_weights, z_loss_coeff=1e-4)` returning `(weighted_ce_sum, unweighted_ce_sum, valid_token_count, z_loss_sum)` in FP32 so the trainer can divide strictly by `global_weight_sum` and `global_valid_tokens` across all microbatches in the optimizer step.

**Phase 3 Acceptance Tests (`pytest tests/test_intra_doc_mask.py`):**
- **Explicit multi-head broadcast tests:** Test **both `B=4, H=8` AND `B=8, H=8`** (catches the silent `[B, T, T]` head-broadcasting bug!) verifying exact `0.0` cross-document leakage when perturbing Document 0's tokens in both self-attention and cross-attention.
- `flex_attention` output matches `[B, 1, T, T]` dense boolean mask reference to `< 1e-3` (BF16) / `< 1e-5` (FP32).

---

### Phase 4 — Scalable Reasoning Generators & Verified Data Pipeline (`scripts/generate_prontoqa.py`, `crates/hula-synth/`, `scripts/prepare_trapdoor_data.py`)

**Files:** `scripts/generate_prontoqa.py`, `crates/hula-synth/src/main.rs`, `crates/hula-synth/src/lua_exec.rs` (new), `scripts/prepare_trapdoor_data.py` (new).

1. **Fix PrOntoQA Scale Within Exact Family-Exclusion Rules (`scripts/generate_prontoqa.py`):**
   - **Respect the verified 1-hop capacity ceiling (`19,000` unreserved families under the existing fictional vocabulary):** Never compromise the sealed `dev` (`6,409` 1-hop families) or `test` (`6,226` 1-hop families) exclusions!
   - Add a **pre-generation combinatorial capacity check** asserting `requested_unique_families[h] <= available_unreserved_families[h]` for every hop `h`.
   - Two clean, compatible knobs for `--stage pretrain_large` (`~350k–500k` unique training pairs ≈ `65–90M` unique tokens):
     - **Option 4A (Zero vocab change — default):** Cap unique 1-hop pairs at **`18,000`** (`<= 19,000` ceiling!) and place the remaining capacity in **2-hop (`150,000` pairs)** and **3-hop (`232,000` pairs)** = **`400,000` unique training pairs (`800,000` prompts ≈ `~70M` unique tokens, `< 1.8×` epochs in a `125M` slice!)**—with `train_easy` (`0–200M` warmup) sampling more heavily from the `18k` 1-hop + `2-hop` pool while `train_full` runs mostly 2- and 3-hop.
     - **Option 4B (Optional disjoint train-only fictional noun expansion):** If >18k unique 1-hop families are desired, add extra verified fictional nouns strictly disjoint from `dev`/`test` pools while preserving `100%` family-level exclusion on all sealed splits.
   - Export plain-text structured twin pairs (`{"pair_id", "hops", "a": {"prompt": "...\nAnswer:", "answer": " True"}, "b": {"prompt": "...", "answer": " False"}}`) and pack with `hula-pack --pack-mode binpack --paired-mode --emit-roles`.
2. **Add Structured Prompt/Answer Output to Existing `hula-synth` (`crates/hula-synth/src/main.rs`):**
   - `main.rs` line 847 already produces separate `(task, prompt, answer)` tuples before concatenating them on line 850!
   - Add `--structured` flag emitting `{"prompt": format!("{} ", prompt), "answer": answer, "meta": {"source": "hula_synth", "task": task}}` (default off for backward compatibility) so `synth_v2` packs cleanly with `hula-pack --pack-mode binpack --emit-roles` with zero heuristic parsing.
3. **Add Procedural `lua_exec` Generator (`crates/hula-synth/src/lua_exec.rs`):**
   - Implements the 6 Lua 5.4 construct families (local state/shadowing, Lua truthiness/`and-or`, numeric `for` loops `1..6` iters train / `7..10` OOD, 1-indexed tables & table pointer-chasing, core Lua builtins, local helper functions/closures) with `25%` single-edit counterfactual mutation pairs.
   - Emits structured `{"prompt", "answer"}` JSONL (and twin-pair JSONL for the counterfactual slice) across `train_easy` (`D1–D2`: `1–5` ops), `train_full` (`D1–D3`: `1–8` ops, `~65M` tokens), `val_id` (`D1–D3`), and **sealed `test_ood` (`D4`: `9–14` ops)**.
   - **Mandatory Verification Gate:**
     - Cross-verify `10,000` random snippets across all 6 families against `data/lua_sft/lua.wasm` (`scripts/lua_worker.mjs`) requiring **`10,000 / 10,000` (`100.0%`) exact output parity**.
     - Run AST/normalized-text decontamination against `data/eval/math_lua_v1/`, `data/eval/instructions_v1/`, and `data/sft_reviewed_v9/lua_sft/` (`0` overlaps required).
4. **One-Command Data Prep (`scripts/prepare_trapdoor_data.py`):**
   - Builds `trapdoor24_shards/` with symlinks for `prose`/`code`/`science`, deterministic 95/5 whole-doc `lua_oss`, bin-packed + role-masked `lua_exec`, `prontoqa` (twin-paired), and structured `synth_v2`, emitting a verified `MANIFEST.json` with SHA-256 hashes and overlap-audit counts.

---

### Phase 5 — Optimizer & Advanced Extensions (`shared/muon.py`, `shared/optim.py`)

Implemented cleanly **after** the AdamW signal baseline (Pilots A–E) is established:

1. **Batched-Expert `MuonAdamW` (`shared/muon.py`):**
   - 5-step bfloat16 Newton-Schulz orthogonalization on 2D hidden matrices AND **per-expert batched 3D orthogonalization** on `[E, out, in]` tensors (never flattening across `E`).
   - Moonlight aspect-ratio RMS scaling (`0.2 * sqrt(max(rows, cols))`), decoupled weight decay, explicit `--core-lr-mult` support for looped cores, and unified `AdamW` parameter groups for embeddings, norms, routers, `p_lane`, and `mHC`.
   - Full `state_dict()` / `load_state_dict()` parity with Phase 2's atomic checkpointing.
2. **Decay-Tail `ModelEMA` (`shared/optim.py`):**
   - Activates at `stable_end_tokens` (`decay = 0.995`), saved alongside `ckpt_final.pt` as `ckpt_final_ema.pt`, evaluated directly via `apply_to`/`restore`.

**Phase 5 Acceptance Tests (`pytest tests/test_muon_wsd.py`):**
- Batched 3D Newton-Schulz on `[32, 256, 512]` matches per-slice 2D Newton-Schulz to `< 1e-4`.
- `MuonAdamW` checkpoint save/resume reproduces exact parameter updates.
- Popos microbenchmark confirms `< 1.0 ms` optimizer overhead per step on a `24.8M` 32-expert model.

---

## 4. Cumulative `100M`-Token Pilot Ablation Ladder (On `popos`)

Every pilot uses **identical model initialization, matched token budget (`100M` tok), matched evaluation sets, and a pilot-scaled depth warmup** (`0–10M` warmup `R_burrow ∈ {0, 4, 8}`, `10M–100M` full `R_burrow ∈ {4, 8, 12, 16}` so deep `12/16` depths are exercised across `90%` of the pilot!):

| Pilot | Cumulative Change (One Variable at a Time) | Primary Decision Metrics |
| --- | --- | --- |
| **A** | Existing `stream` baseline (`AdamW`, unweighted, no isolation) | Baseline 6-domain val NLL, `prontoqa` paired dev acc, `lua_exec` `val_id` EM, `pointer_grid` EM |
| **B** | A + Whole-document `binpack` (zero truncated puzzles) | Isolates pure puzzle-truncation fix |
| **C** | B + `[B, 1, T, T]` intra-doc attention isolation + EOS-transition loss mask | Isolates cross-puzzle interference fix |
| **D** | C + 4-role calibrated answer weighting (`0.25 / 6.0 / eos=1.0`; also check `16.0`) + global-step normalization | Isolates answer-gradient focus + measures real per-role gradient share |
| **E** | D + Counterfactual twin-pair batching (PrOntoQA + counterfactual `lua_exec`) | Isolates label-bias cancellation (paired acc vs. single-prompt acc) |
| **F** | Winning A–E signal baseline + `MuonAdamW` (`core_lr_mult ∈ {1.0, 0.7}`) vs. `AdamW` | Tests Muon efficiency & Core Jacobian `ρ` empirically |
| **G** | Winning config: `K_lanes ∈ {1, 2, 4}` & stopgrad `ce_4` difficulty focusing (active over `10M–100M`!) | Measures lane-scaling curve (`cos(L_i, L_j)`) & `burrow_gain = ce_4 - ce_final` |

---

## 5. Verification & Regression Gate

Before scaffolding `models/trapdoor24/` or launching any `1.0B` run:
1. All new unit tests pass: `cargo test -p hula-pack`, `cargo test -p hula-synth`, `pytest tests/test_shared_data.py tests/test_intra_doc_mask.py tests/test_muon_wsd.py`.
2. Zero regressions across existing Hula suites: `pytest models/loop30/tests/ models/probeloop50/tests/ models/gecko50/tests/ models/shrew16/tests/ tests/`.
3. `10,000 / 10,000` `lua_exec` parity pass against `data/lua_sft/lua.wasm` and `0` overlap audit against `math_lua_v1`, `instructions_v1`, `lua_sft`, and sealed PrOntoQA `dev`/`test` splits.
