# Mantis-Turbo (`25.65M`) — Pilot & Training Plan

> **Concept spec:** [docs/model_concepts/mantis_turbo_concept.md](docs/model_concepts/mantis_turbo_concept.md)  
> **Production package:** [models/mantis_turbo/](models/mantis_turbo/) (`config.py`, `model.py`, `bench.py`, `train.py`, `eval.py`, `tests/`)  
> **Reference verification:** [scripts/check_mantis_turbo.py](scripts/check_mantis_turbo.py)  
> **Target GPU:** `popos` RTX 5070 Ti (`16 GB` VRAM, Blackwell `sm_120`, CUDA 13.2)

---

## 1. Architecture Summary

- **Parameters:** `25,652,976` (`48.93 MiB` BF16; `+819,272` over slot-free `Trapdoor-24M`)
- **KV Cache:** `12.0 MiB` BF16 at `B=1, T=2048` (`O(1)` in cycle count `C`)
- **Two-Gear Alternating Cycle (`A -> B` × `C`, trained exits `C ∈ {6, 9, 12}`):**
  - **Gear A (Fetch & Route):** Slot-free `Trapdoor-24M` 32-expert micro-MoE Burrow core + 4-lane `mHC` (automatically uses Blackwell CUDA custom kernels on `popos` and Metal 3 / Accelerate AMX kernels on Mac).
  - **Gear B (Compare & Write):** Parameter-free lane RMS → 4-lane peer attention (`rank=32`, FP32 controller) → gated SwiGLU signed writeback (`5.534` training MFLOPs/token/cycle).
  - **Exit Boundary:** Weighted 4-lane collapse → `x = RMSNorm(p) + α · RMSNorm(h_sync)` (`α = 0.1` default) → token-wise dense Coda SwiGLU.
- **Compute vs. Paired Trapdoor (`T=2048`):**
  - `Mantis(C=6)`: `278.565` MFLOPs/tok vs. `Trapdoor(R=8)`: `279.414` (`-0.30%`) and `Trapdoor(R=12)`: `347.522` (`-19.84%`).
  - `100M` Pilot (`65%` shallow, `15%` deep, `20%` 30/40/30 cooldown): `312.408` vs. `313.468` MFLOPs/tok (`-0.34%`).

---

## 2. Data Plan: 100M Smoke/Pilot vs. 1B Full Run

### Current `popos` Inventory (`~/Projects/trainingdata/` & `~/Projects/hula_shards/shards_8k/`)

| Status | Dataset | Size / Tokens | Role in Plan |
|---|---|---:|---|
| **Already packed (`shards_8k/`)** | `prose` (FineWeb-Edu), `code` (algebraic-stack + hula_custom), `science` (proof-pile-2), `lua_oss` (`14.7M`), `synth_2048` (`322M`), `prontoqa_2048` (`75.7M` + `14.9M` easy), `lua_exec[_pairs]_2048` (`73.9M` + `17.4M` easy), `loop_fuel_2048` (`99.7M`) | `~3.3B` packed tok | **100M pilot** (zero prep) + base domains of **1B run** |
| **Raw on `popos` (pack for 1B)** | `dclm_edu/` (`6.9 GB`, `~5.0B` tok), `finemath/finemath-4plus/` (`18 GB`, `~9.6B` tok), `starcoderdata/lua/` (`1.0 GB`, `~800M` tok), `OpenFrontier-10K/` (`103 MB`, `~30–50M` tok) | `~15.5B` new tok | **1B upgraded mix** (eliminates `lua_oss` 4.3× repetition, upgrades math & prose, adds cooldown traces) |
| **Skip / Post-train only** | `loop30_synth/`, `probeloop50_synth/` (superseded by `shared_synth_v2`); `trapdoor24_icot/` (Stage-2 iCoT) | — | Exclude from pretraining |

### A. 100M Smoke / Pilot Run — Frozen `shards_8k/` Parity Mix (Zero Prep)
Use the **exact existing 8-domain `Trapdoor-24M` mix** already packed in `popos:~/Projects/hula_shards/shards_8k/`:
- **Stable (`0–80M`):** `prose` `37.5%`, `code` `18.75%`, `science` `9.375%`, `lua_oss` `6.25%`, `prontoqa` `12.5%`, `synth` `9.375%`, `lua_exec` `3.125%`, `lua_exec_pairs` `3.125%`.
- **Cooldown (`80–100M`):** `prose` `31.25%`, `code` `15.625%`, `science` `12.5%`, `lua_oss` `6.25%`, `prontoqa` `15.625%`, `synth` `9.375%`, `lua_exec` `4.6875%`, `lua_exec_pairs` `4.6875%`.
- **Why freeze the mix for 100M:** Isolates the architecture/schedule deltas cleanly against paired `Trapdoor-24M` without confounding data changes, starts immediately tomorrow morning, and keeps every domain `< 0.5` epochs. Then run the frozen transfer bridge on the already-packed `loop_fuel_2048/` (`99.7M` tok).

### B. 1B Full Run — Upgraded High-Signal Mix (All Domains `<= 1.0` Epoch)
Before launching the 1B run, pack 4 new additive shard directories into `~/Projects/hula_shards/shards_8k/` (leaving existing domains intact):
1. `prose_dclm/` (`~600M` train + `5M` val from `dclm_edu/`)
2. `finemath/` (`~500M` train + `5M` val from `finemath/finemath-4plus/`, ~6–8 shards)
3. `lua_starcoder/` (`~250M` train + `5M` val from `starcoderdata/lua/`, filtered `200 <= chars <= 32k`, `max_line < 200`, 98/2 repo-level split)
4. `openfrontier_2048/` (`~25–35M` train from `OpenFrontier-10K/data/default/`, filtered `<= 2048` tok, binpacked + roles, cooldown-only)

| Domain (`shards_8k/`) | Stable (`0–800M`) | Cooldown (`800–1000M`) | Total Used | Shard Pool | Epochs |
|---|---:|---:|---:|---:|---:|
| `prose_dclm` *(new)* | `22.0%` (`176M`) | `14.0%` (`28M`) | `204M` | `600M` | `0.34×` |
| `prose` *(FineWeb-Edu)* | `12.0%` (`96M`) | `8.0%` (`16M`) | `112M` | `1,200M` | `0.09×` |
| `finemath` *(new, FineMath-4+)* | `14.0%` (`112M`) | `18.0%` (`36M`) | `148M` | `500M` | `0.30×` |
| `science` *(proof-pile-2)* | `6.0%` (`48M`) | `4.0%` (`8M`) | `56M` | `600M` | `0.09×` |
| `code` *(algebraic-stack + custom)* | `12.0%` (`96M`) | `8.0%` (`16M`) | `112M` | `600M` | `0.19×` |
| `lua_starcoder` *(new)* | `7.5%` (`60M`) | `6.0%` (`12M`) | `72M` | `250M` | `0.29×` |
| `lua_oss` *(Lua 5.4 docs/OSS)* | `1.5%` (`12M`) | `1.0%` (`2M`) | `14M` | `14.7M` | `0.95×` |
| `prontoqa` (`_2048`, paired+roles) | `9.0%` (`72M`) | `10.0%` (`20M`) | `92M` | `75.7M` (+`14.9M` easy) | `~1.0×` |
| `synth` (`_2048`, roles) | `7.0%` (`56M`) | `6.0%` (`12M`) | `68M` | `322M` | `0.21×` |
| `lua_exec` + `lua_exec_pairs` (`_2048`) | `6.0%` (`48M`) | `7.0%` (`14M`) | `62M` | `73.9M` (+`17.4M` easy) | `~0.7×` |
| `loop_fuel` (`_2048`, roles) | `3.0%` (`24M`) | `12.0%` (`24M`) | `48M` | `99.7M` | `0.48×` |
| `openfrontier` (`_2048`, cooldown-only) | `0.0%` (`0M`) | `6.0%` (`12M`) | `12M` | `~30M` | `~0.4×` |
| **Total** | **100% (`800M`)** | **100% (`200M`)** | **`1,000M`** | | **All `<= 1.0×`** |

*(Summary mix: `31.6%` prose, `20.4%` math/science, `19.8%` code/Lua, `27.0%` structured/Loop-Fuel reasoning, `1.2%` frontier cooldown traces.)*

**Pack the 4 new domains on `popos` (`scripts/prepare_mantis_1b_data.py`):**
```bash
# Quick smoke verification into /tmp/test_shards_8k
uv run python scripts/prepare_mantis_1b_data.py --smoke --out-shards /tmp/test_shards_8k

# Full 1B shard pack into ~/Projects/hula_shards/shards_8k
uv run python scripts/prepare_mantis_1b_data.py
```

**Launch the upgraded 1B run (once the 100M pilot clears Step 4):**
```bash
uv run python -m models.mantis_turbo.train \
  --stage mantis_turbo --pilot-scale 1.0 --mix v2_1b --schedule ordered \
  --kernels custom --run-name mantis_turbo_1B_v2
```

---

## 3. Step-by-Step Execution Plan (`popos`)

### Step 0 — Sync & Sanity Check
```bash
./scripts/sync_to_popos.sh
ssh popos 'export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH" && cd ~/Projects/hula && uv run python -m scripts.check_mantis_turbo && uv run pytest -q models/mantis_turbo/tests/ models/trapdoor24/tests/'
```

### Step 1 — Mandatory RTX 5070 Ti Hardware Gate (VRAM & Throughput)
Verify worst-case `C=12`, `batch_tokens=65,536`, `T=2048`, compiled BF16 (`peak_reserved <= 12.0 GiB`, `free >= 2.0 GiB`):
```bash
uv run python -m models.mantis_turbo.bench \
  --mode train --cycles 12 --optimizer muon --micro-batches 2,4 \
  --kernels custom --compare-trapdoor
```
- **If `B_micro=4` and `B_micro=2` both exceed `12.0 GiB` reserved:** re-run with `--grad-ckpt-compare` first (checkpoints Gear B only), then `--grad-ckpt-burrow` if still over budget.
- Record `ms/step`, `tok/s`, `TF/s`, and `peak_reserved` for both `Mantis-Turbo(C=12)` and `Trapdoor-24M(R=16)`.

Also run the `C=6` vs `R=12` throughput + generation latency check:
```bash
uv run python -m models.mantis_turbo.bench \
  --mode train --cycles 6 --optimizer muon --micro-batches 4 \
  --kernels custom --compare-trapdoor

uv run python -m models.mantis_turbo.bench \
  --mode decode --batches 1,32 --prompts 512,1920 --gen-tokens 128 \
  --kernels custom
```

### Step 2 — Exit Boundary Screen (Slot-Free Trapdoor-24M Control)
Screen the new normalized Coda boundary (`α ∈ {0.0, 0.01, 0.03, 0.1}`) on slot-free `Trapdoor-24M` using the exact paired schedule (`pilot_scale=0.1` = `100M` tokens, ~10–12 min/arm on RTX 5070 Ti):
```bash
# Baseline original boundary (normalize=False, alpha=0.0)
uv run python -m models.mantis_turbo.train \
  --stage trapdoor24_paired --pilot-scale 0.1 --schedule ordered \
  --no-exit-normalize --exit-alpha 0.0 --kernels custom \
  --run-name pilot_td24_paired_orig_100M

# Normalized boundary + alpha=0.1 (repeat with 0.01, 0.03 if needed)
uv run python -m models.mantis_turbo.train \
  --stage trapdoor24_paired --pilot-scale 0.1 --schedule ordered \
  --exit-normalize --exit-alpha 0.1 --kernels custom \
  --run-name pilot_td24_paired_norm_a01_100M
```
Pick the winning boundary `(exit_normalize, exit_alpha)` on development loss and lock it for Step 3 (also keep one `mantis_turbo_orig_exit` arm as the original-boundary control).

### Step 3 — 100M-Token Core Pilot Arms (`ordered` vs `shuffled` vs `context_only`)
All arms share identical tokenizer, shard order, seed (`1729`), batch ramp (`32k -> 65k` at `30M`), MuonAdamW (`core_lr_mult=0.7`), and exact `1,984`-update schedule (`65M` growth, `229` deep pre-cooldown updates, `{6: 92, 9: 121, 12: 92}` cooldown exits). Multi-exit validation (`C ∈ {0, 6, 9, 12}`) + Gear B interventions log automatically at pre-growth (`65M`), pre-cooldown (`80M`), and final (`100M` + EMA).

```bash
# Arm 1: Mantis-Turbo (ordered growth 6->12 @ 65M, cooldown 6/9/12 @ 80M)
uv run python -m models.mantis_turbo.train \
  --stage mantis_turbo --pilot-scale 0.1 --schedule ordered --kernels custom \
  --run-name pilot_mantis_turbo_ord_100M

# Arm 2: Mantis-Turbo (shuffled pre-cooldown growth timing control)
uv run python -m models.mantis_turbo.train \
  --stage mantis_turbo --pilot-scale 0.1 --schedule shuffled --kernels custom \
  --run-name pilot_mantis_turbo_shuf_100M

# Arm 3: Context-only comparison ablation (from scratch; tests whether peer diff beats extra dense FFN)
uv run python -m models.mantis_turbo.train \
  --stage mantis_turbo_context_only --pilot-scale 0.1 --schedule ordered --kernels custom \
  --run-name pilot_mantis_turbo_ctxonly_100M

# Arm 4: Original-boundary Turbo control (normalize=False, alpha=0.0)
uv run python -m models.mantis_turbo.train \
  --stage mantis_turbo_orig_exit --pilot-scale 0.1 --schedule ordered --kernels custom \
  --run-name pilot_mantis_turbo_origexit_100M
```
*(If `pilot_td24_paired_norm_a01_100M` won Step 2, also run its `--schedule shuffled` counterpart so ordered vs. shuffled is measured on both architectures.)*

### Step 4 — Multi-Exit & Reasoning Evaluation
Evaluate every final EMA checkpoint across exits `0, 6, 9, 12, 15`, all 6 Gear B interventions, PrOntoQA (4h, 5h, and combined 4+5h), and `lua_exec` (`val_id` & OOD `D4`):
```bash
uv run python -m models.mantis_turbo.eval \
  --ckpt runs/mantis_turbo/pilot_mantis_turbo_ord_100M/ckpt_final_ema.pt \
  --tokenizer /home/nsledgianowski/Projects/trainingdata/loop30_tokenizer/tokenizer.json \
  --data-dir /home/nsledgianowski/Projects/hula_shards/shards_8k \
  --cycle-sweep 0,6,9,12,15 --kernels custom \
  --out-json runs/mantis_turbo/pilot_mantis_turbo_ord_100M/eval_sweep.json
```
Then run the frozen Loop-Fuel / `math_lua_v1` transfer bridge using one identical frozen curriculum across the winning Turbo arm and paired Trapdoor-24M arm (mapping `8/12/16` draws to `6/9/12` cycles).

---

## 4. Go / No-Go Decision Criteria

From [docs/model_concepts/mantis_turbo_concept.md](docs/model_concepts/mantis_turbo_concept.md):

1. **Speed Criterion (`C=6` vs `Trapdoor R=12`):**
   - `>= 15%` higher training throughput **OR** `>= 15%` lower batch-1 median decode latency, **AND**
   - Held-out text loss within `0.03` nats/token, **AND**
   - Mean paired reasoning accuracy within `2.0 pp`.
2. **Reasoning Criterion (`C=6` vs compute-matched `Trapdoor R=8`):**
   - `>= +3.0 pp` on combined 4-hop + 5-hop PrOntoQA pairs (reporting 4h and 5h separately), **AND**
   - At most `-2.0 pp` regression on Lua `D4` exact match, confirmed across 3 seeds with twin-group bootstrap.

**If either criterion passes:** graduate to a full **`1B` (or `2B`) token run** (`--pilot-scale 1.0`, ~1.5–2 hrs on RTX 5070 Ti), optionally upgrading the pretraining shard mix with the newly pulled corpora on `popos`:
- `~/Projects/trainingdata/dclm_edu/` (`5.0B` high-edu English prose)
- `~/Projects/trainingdata/finemath/finemath-4plus/` (`9.6B` worked step-by-step math explanations)
- `~/Projects/trainingdata/starcoderdata/lua/` (`~2.88 GB` real Lua source code)
- Scaled `Loop-Fuel` reasoning & code-planning pairs

**If neither criterion passes:** keep whichever exit boundary (`normalize`, `alpha`) and growth schedule (`ordered` vs `shuffled`) won on `Trapdoor-24M`, and pivot to `Badger-48M` (cross-token latent carry for multi-token Lua/GSM8K synthesis).
