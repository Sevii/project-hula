# PistolShrimp-26M (`pistolshrimp26`)

**"Inverted Trapdoor" 32-Piston World-Model Prefill Loop (`26,355,776` exact parameters).**

PistolShrimp-26M inverts Trapdoor-24M: instead of running `0` loops on the prompt and `12` serial loops on every generated token, it compresses the prompt into **`M = 32` World Pistons**, runs **`R_piston ∈ {8, 12, 16}`** heavy MoE + all-to-all reasoning loops **once at prefill**, evicts the raw Stage-1 KV cache completely, and streams arbitrarily long outputs via a **`1`-layer non-looped fast decoder (`0` loops/token, `0.16 MiB ≤ 0.53 MiB` live KV state)**.

## Architecture & Parameter Ledger (`26,355,776` params)

- **Stage 1: Token Encoder (`13,898,816` params):** Tied `Emb (8,192 x 512)` + `4` untied dense causal blocks (`Blk_1024`) + raw verification `Latch (262,720)` (evicted right after prefill).
- **Piston Compressor (`541,248` params):** `P_seed [32, 512]` + `PistonInitCrossAttn` over `(K_raw, V_raw)`.
- **Stage 2: Shared `PistonLoopCore` (`8,374,464` params, `R_piston = (8, 12, 16)`):** Bidirectional `32x32` Piston Self-Attn (`8Q/8KV`) + Raw-Latch Verification Cross-Attn + `Exp_256(E=16, S=1, top_k=2)` Micro-MoE + `SyncAnchor` anchored to `P^{(0)}`.
- **Stage 3: `1`-Layer Fast Answer Decoder (`3,541,248` params, `0` loops/token):** `128`-tok Local Sliding Causal Self-Attn + `32`-Piston World Cross-Attn + SwiGLU (`1,280`) + `final_norm`.

## Causality & Pretraining Bindings

- **Segment-Boundary Piston Folding:** Cuts strictly at `<|eos|>` document boundaries, `.role.bin` prompt-end triggers (`role == 2` starts) on structured/twin domains, and causal `256`-token chunks on plain streams (detaching `P_prev` across chunk folds for `O(1)` BPTT memory while preserving full gradients from Chunk `c+1`'s Stage-3 decoder into Chunk `c`'s Stage 1+2).
- **Stage-1 Auxiliary LM Loss (`stage1_aux_loss_coeff = 0.10`):** Zero extra parameters via tied `tok_emb.weight`, training Stage 1 directly on every token position.

## Zero-Training Kill-Switches

- `piston_mode="zero_loops"` (or `cycles=0`) — skips `PistonLoopCore` (`R_piston = 0`), testing whether looped prefill world-synthesis beats static prompt compression.
- `piston_mode="mask_pistons"` — zeroes Stage 3's `32`-Piston World Cross-Attention, forcing reliance on the `128`-token local sliding window alone.

## 1B Pretraining Findings (`pistolshrimp26_nextgen1b_1b_v1`, 2026-12-30)

Completed a full `1,000,013,824`-token (`19,837`-step) fresh `1B` pretrain on `nextgen_1b_v1` (`--pretrain-v2 --micro-batch-size 4 --no-grad-ckpt --kernels custom`, RTX 5070 Ti) in **`6h 20m`** (`22,781 s`, `~43.9k tok/s` avg, `0` nonfinite retries, `7,266 MiB` peak reserved VRAM in preflight; `ckpt_pre_growth.pt`, `ckpt_stable.pt` @ `800M`, `ckpt_final.pt`, and `ckpt_final_ema.pt` saved).

### What Worked
- **Decode speed & live KV footprint:** Preflight confirmed **`2,191 tok/s`** (`T = 512`) and **`2,162 tok/s`** (`T = 1,920`) single-token decode with **`0.156 MiB`** (`163,840 B`) persistent live KV cache (`~13.8×` faster decode and `~75×` smaller KV cache than `Nautilus-24M`).
- **Custom `sm_120` kernel parity & stability:** FP32 `max_err = 6.7e-7`, BF16 matched `max_err = 0.00781`, zero nonfinite retries across all `19,837` updates.
- **Short-answer structured domains trained reasonably well:** Final EMA `val_loss` reached `0.4657` (`lua_exec`), `0.6378` (`lua_func_tests`), `0.8291` (`loop_fuel_pretrain`), `1.1094` (`state_transitions`), `1.2674` (`schema_tables_logs`), and `1.2861` (`prontoqa`).

### Bottlenecks & Failure Modes Observed
1. **High aggregate LM perplexity (`2.6317` raw / `2.6322` EMA at `1.0B`):**
   - Depth scaling at `1.0B` was monotonic (`R = 8: 2.6329` → `R = 12: 2.6317` → `R = 16: 2.6304`, EMA `2.6341 → 2.6322 → 2.6309`), but the total `R = 8 → 16` gain was tiny (`-0.0025` nats).
   - Long-context prose/code/math domains paid a steep tax from the `1`-layer `128`-token sliding decoder + `32`-piston bottleneck: `prose_dclm = 3.6099`, `prose = 3.9204`, `science = 3.2311`, `code = 2.8896`, `finemath = 2.6899`, `lua_starcoder_clean = 2.5356`, `lua_oss = 2.4846`, `reading_twins = 2.4414`.
   - For scale on the exact same `nextgen_1b_v1` validation cohorts, `Nautilus-24M` reached `val_loss = 2.1237` at `300M` (`2.0446` at `350M`, pre-cooldown) and `Termite-35M` reached `2.2863` after a `100M` pilot.
2. **Severe Stage-2 MoE expert collapse (`PistonLoopCore`, `E = 16, S = 1, top_k = 2`):**
   - `load_min = 0.0` on **`1,912 / 2,014`** logged steps after step `50`; `bias_clamp_frac` pegged at **`0.1875`** (`3 / 16` experts saturated at the `±2.0` load-balance bias ceiling).
   - Final eval `load_entropy` fell to **`0.292`** (`lua_exec`, `load_max = 0.50`, `rel_load_max = 8.0`), **`0.382`** (`prontoqa`), **`0.513`** (`reading_twins`), and **`0.552`** (`prose_dclm`, `rel_load_max = 7.99`), meaning `2` of `16` routed experts monopolized piston routing.
   - Likely cause: Stage 2 routes only `M = 32` pistons per `256`-token chunk (`8×` fewer routed rows per update than full-sequence MoE), starving the bias balancer while the shared expert absorbs baseline capacity.
3. **Depth-transition spikes before `R = 12` entered training:** `val_loss_c12` drifted up to `3.67–3.98` during `0–400M` (`100% R = 8`) before snapping down to `2.8013` by `500M` once `R = 12` began training at `400M`.
4. **Training throughput was CPU/dispatch-bound (`~6h 20m` total; `~3h 14m` in `650M–1000M` alone):**
   - Phase breakdown: `0–400M` (`R = 8`, no ckpt) took `~29.1 min / 100M` (`~57.7k tok/s`, `84%` GPU util, `139 W`); `400–600M` (`R = 8/12`, no ckpt) took `~33.9 min / 100M` (`83%` util, `132 W`); **`650–1000M` (`R = 8/12/16` with `ckpt_c12_only=True`) slowed to `~50.9 min / 100M`**, with `R = 16` steps dropping to **`20.4k tok/s`** in preflight, **`53%` GPU util**, and **`95 W`** power draw.
   - **Per-cycle × per-wave checkpointing overhead (`model.py:1320, 1552`):** `ckpt_c12_only=True` wrapped every single cycle inside `checkpoint(..., use_reentrant=False)` across up to `7` sequential waves (`7 × 16 = 112` Python checkpoint calls/microbatch ≈ `~896`/step) on tiny `[4, 32, 512]` (`128`-row) tensors, even though uncheckpointed `B4 R12` only used `7.1 GiB` VRAM (vs `12.0 GiB` limit) and checkpointed `B4 R16` used `3.5 GiB` allocated.
   - **Per-segment / per-wave GPU→CPU sync stalls (`model.py:114–115, 1369, 1415, 1579, 1586`):** `valid_bool[...].any().item()` ran once per segment (`28–109` syncs/microbatch → up to `~800` CUDA stream syncs/step on short-doc domains like `lua_exec`), plus `k_valid.all().item()` per wave, `doc_ids`/`aux_roles` `.cpu().tolist()`, and Python `seg_grid` list-building + 4 CPU→GPU copies in Stage 3 (`model.py:748–762`).
   - **Secondary overheads:** `7` serial plain-stream folding waves (`chunk_size = 256`) fragmenting Stage-2 launches into `128`-row batches, plus a second full `8,192`-vocab LM head + FP32 CE in `_compute_stage1_aux_loss`.

### Recommended Next Checks & v2 Levers
- **Before any `2B` extension:** Run `piston_mode="zero_loops"` / `mask_pistons` kill-switches and paired `prontoqa` / `lua_exec` evals on `ckpt_final_ema.pt` (and optionally Stage-2 mini-Path A) to verify whether the `13.8×` decode speedup translates into real reasoning accuracy.
- **Top v2 architecture & speed fixes if iterating:**
  1. **Fix Stage-2 MoE collapse:** Remove the shared expert (`S = 0`) or replace Stage-2's `16`-expert MoE with a dense / smaller-`E` (`E = 8`) FFN + stronger/unclamped load balancing scaled for low piston token count.
  2. **Strengthen Stage-3 decoder:** Upgrade Stage 3 from `1` layer to `2` fast non-looped decoder layers (or widen `local_window` from `128` → `256`) to recover prose/code/math perplexity while keeping `0`-loop generation speed.
  3. **Eliminate training CPU stalls (`~1.5–2.5h` savings at `1B`):** Disable `ckpt_c12_only` for `mb=4` (or checkpoint per wave instead of per cycle), remove per-segment/per-wave `.item()` GPU→CPU syncs (precompute segment validity on CPU alongside `_build_segment_plan`), and avoid rebuilding `seg_grid` in Python lists.

## Quick Commands

```bash
# CPU invariant & parity gate
.venv/bin/python -m scripts.check_pistolshrimp26

# Unit & training recovery tests
.venv/bin/pytest -v models/pistolshrimp26/tests/

# GPU preflight & 100M pilot via hula-q
hula-q submit queues/pistolshrimp26_preflight.yaml
hula-q submit queues/pistolshrimp26_pilot_100m.yaml
```
