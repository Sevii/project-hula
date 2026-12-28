# Hula training curriculum v1 — Pre-training addendum for next-generation Mantis-Raptor

**Addendum to [Hula training curriculum v1](training_curriculum_v1.md) (Section 1: Pre-training).** Keep `pretrain_v1` (`mantis50_v1`) frozen for all existing 1B comparisons and continuation baselines. Apply the changes below as **`pretrain_v2`** before launching fresh 2B runs or multi-arm [Raptor successor](../docs/model_concepts/mantis_raptor_successor_experiments.md) pretraining pilots (`Raptor-Asymmetric`, `Prime top-4`).

This addendum synthesizes code and telemetry findings from [MANTIS50_TRAINING_PLAN.md](../MANTIS50_TRAINING_PLAN.md), [models/mantis50/training.py](../models/mantis50/training.py), [models/mantis50/continuation.py](../models/mantis50/continuation.py), [docs/audits/mantis50_full_v1.json](../docs/audits/mantis50_full_v1.json), [docs/audits/mantis_prime_warmup_check_v1.json](../docs/audits/mantis_prime_warmup_check_v1.json), [docs/audits/mantis_raptor_preflight_v1.json](../docs/audits/mantis_raptor_preflight_v1.json), and [docs/mantis_tokenizer.md](../docs/mantis_tokenizer.md).

## Summary of gaps in `pretrain_v1`

| Area | Observed issue in `pretrain_v1` | Proposed fix for `pretrain_v2` |
|---|---|---|
| Depth schedule | Default eval depth `C=9` receives only **8.0%** of 2B positions (**0%** during the first 1.6B stable tokens) and arrives simultaneously with `1-sqrt` LR decay | Progressive / early-mixed depth (`C=6` → `C=6/9` → `C=6/9/12`) with `C=9` trained at peak LR |
| Early MoE balance | Warmup `load_max` spikes to **43.0%** (27× uniform) with up to **20/64 dead experts**; `sign` bias lacks zero-centering | Warmup-boosted `load_balance_eta` (`5e-3 → 1e-3`), zero-centered bias after clamping, and relative peak load `E × load_max` |
| WSD continuation | `continue_1b` resumes from post-cooldown `ckpt_final.pt`, forcing LR re-warmup, mix snap-back, and depth regression (`6/9/12 → 6`) | Branch 1B/2B extensions from a pre-growth stable checkpoint (`ckpt_pre_growth.pt`), not post-cooldown `ckpt_final.pt` |
| Desktop VRAM & recovery | `C=12` with `mb=4, --no-grad-ckpt` reserves **14,340 MiB** on 16 GB; `retry_nonfinite` is hardcoded `False` | Enable depth-conditional checkpointing (`cycles >= 12`) or `mb=2` (`7,950 MiB`), and expose `--retry-nonfinite` |
| Telemetry & EMA | Validation routing diagnostics probe only `prose_dclm`; fixed `ema_decay = 0.995` spans 65% of pilot cooldown vs 3.3% of 2B cooldown | Probe `prose_dclm`, `lua_exec`, and `prontoqa` in `validate()`; scale `ema_decay` by cooldown update count |
| Data pools & tokenizer | 2B exhausts `83–88%` of `Loop Fuel`, `PrOntoQA`, and `Paired Lua`; `lua_oss` is squeezed to `0.5%` (`10M`); refitted 8K BPE saves **5.0%** tokens at 0 params | Run the 8K tokenizer pilot first, expand clean Lua 5.4 and fresh Stage-2 Loop Fuel pools, ablate cooldown-only `OpenFrontier`, and clean continuous-stream EOS masking |

---

## 1. Depth schedule and cooldown interaction

In the [2B replay audit](../docs/audits/mantis50_full_v1.json), `mantis50_v1` allocates scheduled positions as:

| Depth | `pretrain_v1` 2B share | When active |
|---|---:|---|
| `C=6` | 71.0% (`1,420.0M`) | `0–65%` exclusively, `30%` of cooldown (`80–100%`) |
| `C=9` | **8.0%** (`160.0M`) | **Cooldown only** (`40%` of `80–100%`) |
| `C=12` | 21.0% (`420.0M`) | `65–80%` exclusively, `30%` of cooldown (`80–100%`) |

Two problems follow:
1. **Default evaluation depth (`C=9`) never sees peak learning rate.** The model spends `1.3B` tokens specializing for `C=6`, jumps instantaneously to `C=12`, and meets `C=9` only after [WSD `1-sqrt` decay](../shared/optim.py) begins. Because `1 − sqrt(progress)` drops half of the learning rate in the first quarter of cooldown, `C=9` (and newly activated `OpenFrontier` and `12% Loop Fuel`) receive very little high-LR plasticity.
2. **Poor alignment with `Raptor-Adaptive` (`{6, 9}`).** Training `2.6×` more on `C=12` than `C=9` produced `83/200` long rules at `C=9` vs `79/200` at `C=12`—extra depth beyond nine did not pay off, while `C=9` was under-exposed during stable training.

**Proposed `pretrain_v2` depth schedule** (matched or slightly lower average training FLOPs):

| Horizon fraction | `pretrain_v1` | Proposed `pretrain_v2` | Approx. `C=6 / 9 / 12` share |
|---|---|---|---|
| `0% – 40%` | `C=6` | `C=6` | Fast representation formation |
| `40% – 65%` | `C=6` | Shuffled `50% C=6 / 50% C=9` | Introduces `C=9` at peak LR |
| `65% – 80%` | `C=12` | Shuffled `25% C=6 / 45% C=9 / 30% C=12` | Eliminates the `6 → 12` shock |
| `80% – 100%` (cooldown) | `30/40/30` (`6/9/12`) | `30/40/30` (`6/9/12`) | Same final multi-depth distribution |

Across the full run this shifts total exposure from `71% / 8% / 21%` (`6 / 9 / 12`) to **`62.25% / 27.25% / 10.5%`**—more than tripling `C=9` exposure at peak LR while reducing total training FLOPs slightly (~1.5% fewer average cycles per position). Validate on a matched 100M pilot comparing `C=6`, `C=9`, and `C=12` losses plus post-Path-A long rules and Lua pairs.

---

## 2. Early MoE load balancing and routing telemetry

### Fix warmup expert collapse

In the [93-step Prime warmup audit](../docs/audits/mantis_prime_warmup_check_v1.json) (normal LR warmup), `load_entropy` fell from `0.906` to `0.510` by step 20 (`622K` tokens), `load_max` hit `43.0%` (27× the `1.56%` uniform target), and up to `20/64` experts went completely inactive (`13–16` still dead at step 93). [Raptor’s preflight](../docs/audits/mantis_raptor_preflight_v1.json) exhibited the same immediate concentration (`a_load_max = 28.6%`, `b_load_max = 34.5%` by step 4).

Two mechanisms in [models/trapdoor24/model.py](../models/trapdoor24/model.py) and [models/mantis50/training.py](../models/mantis50/training.py) cause this:
1. `load_balance_eta = 1e-3` is too small during early warmup to keep pace with router weight updates, requiring hundreds of steps to revive collapsed experts.
2. `bias = clamp(bias + η · sign(1/E − fracs), −limit, limit)` has no zero-mean constraint; when a few experts are overloaded and most are slightly underloaded, `sum(sign(...)) > 0`, drifting the entire bias vector toward `+limit` where saturated entries lose steering authority.

**Required trainer updates before fresh pilots or 2B runs:**
- **Zero-center `load_balance_bias` after clamping:** `bias = bias - bias.mean()`. Subtracting a scalar constant is strictly invariant for `topk(logits + bias)` and prevents clamp saturation across any bank size `E`.
- **Warmup-boost `load_balance_eta`:** Start at `5e-3` through warmup (`0–3%` of tokens), anneal linearly to `1e-3` by `10%`, hold at `1e-3` through `90%`, then decay to `0` over `90–100%`. For unequal banks (`Raptor-Asymmetric`), continue scaling each bank by `sqrt(32 / E)`.
- **Log bank-normalized peak load:** Add `a_rel_load_max = E_A * a_load_max` and `b_rel_load_max = E_B * b_load_max` (uniform = `1.0` for any `E`) alongside raw `load_max`, plus bias mean/std/clamp-hit fraction and router logit std during warmup.

### Expand validation routing diagnostics beyond prose

Currently `validate()` in [models/mantis50/training.py](../models/mantis50/training.py) calls `model.routing_diagnostics()` on `next(iter(batches))` (`prose_dclm`) only. Extend full-validation routing diagnostics to three fixed single-batch cohorts—**`prose_dclm`**, **`lua_exec`**, and **`prontoqa`**—at `C=9`. This adds under two seconds per full validation and directly tracks whether Gear B’s `b_switch_rates`, `b_routed_rms`, and `b_update_cosine` specialize on code and multi-hop rules during pretraining.

---

## 3. Clean WSD continuation contract and horizon-scaled EMA

### Branch extensions from pre-growth stable state

[Mantis50ContinuationConfig](../models/mantis50/continuation.py) currently extends a `100M` pilot to `1B` by resuming from post-cooldown **`ckpt_final.pt`**. That checkpoint has already decayed LR to `0.01×` peak, decayed `balance_eta` to `0`, run `C=6/9/12` depth, and shifted to cooldown domain weights (`12% Loop Fuel`, `7% OpenFrontier`). Resuming from it forces an artificial LR re-warmup (`100M → 127M`), snaps domain weights back to stable, snaps depth back down to `C=6` for `550M` tokens, and leaves `easy_split_end_tokens` (`20M`) and `batch_ramp_tokens` (`30M`) mismatched against fresh `2B` runs (`400M` and `600M`).

**Contract for `pretrain_v2`:**
- Save a dedicated **`ckpt_pre_growth.pt`** right before the first depth or cooldown transition (e.g., at `40M` in a `100M` pilot if using the `pretrain_v2` depth schedule, or `65M` under `pretrain_v1`) in addition to `ckpt_stable.pt` (`80M`) and `ckpt_final.pt` (`100M`).
- Use `ckpt_final.pt` / `ckpt_final_ema.pt` **only** to evaluate the 100M pilot. Branch any 1B or 2B continuation strictly from the pre-growth stable checkpoint (peak LR, stable mix, active `balance_eta`, no cooldown shock).
- For final `2B` production candidates, prefer a **fresh uninterrupted 2B run** so `easy_split_end_tokens` and `batch_ramp_tokens` scale cleanly with horizon.

### Scale EMA decay and check weight decay at 2B

At `batch_tokens = 65,536`, a fixed `ema_decay = 0.995` (effective window ~200 steps) averages **65%** of a `100M` pilot’s cooldown (`305` steps) but only **3.3%** of a `2B` run’s cooldown (`6,104` steps).
- Scale `ema_decay` by cooldown length so the effective window tracks ~10–15% of cooldown steps (e.g., `0.985` for `100M` pilots, `0.997` for `1B`, `0.9985` for `2B`).
- Log per-group parameter RMS norms across `100M`, `1B`, and `2B` to confirm that fixed `weight_decay = 0.1` and `muon_weight_decay = 0.05` do not over-shrink weights over `39,674` steps.

---

## 4. Desktop 16 GB reliability for 2B runs

The current [2B Raptor queue](../queues/mantis_raptor_full_2b.yaml) specifies `--micro-batch-size 4 --no-grad-ckpt`, which reserves **`14,340 MiB`** at `C=12` ([preflight audit](../docs/audits/mantis_raptor_preflight_v1.json)). That leaves under 2 GiB on the 16 GB RTX 5070 Ti—creating a high risk of a late-run OOM when depth reaches `C=12` (or when adding small activation tensors in `Raptor-Split` / `Raptor-Memory`). Meanwhile [models/mantis_raptor/train.py](../models/mantis_raptor/train.py) calls `run_training()` with `retry_nonfinite=False`.

**Reliability changes for `pretrain_v2` desktop runs:**
1. **Depth-conditional activation checkpointing:** Keep checkpointing off at `C=6` and `C=9` (`9.38` / `11.82 GiB` reserved) and turn it on automatically for `cycles >= 12` (`5.10 GiB` reserved). Alternatively, run `--micro-batch-size 2 --no-grad-ckpt` (`7.95 GiB` reserved at `C=12`, only ~6% slower at `29,638` vs `31,561 pos/s`).
2. **Expose `--retry-nonfinite` on CLI** for 2B jobs so a single transient BF16 spike triggers the existing diagnostic + FP32 replay path in [models/mantis50/training.py](../models/mantis50/training.py) instead of aborting an overnight run, while still logging every retry event to `metrics.jsonl` and failing if retries repeat.

---

## 5. Data mix, shard headroom, and tokenizer timing

### Shard headroom at 2B and beyond

At 2B positions under `mantis50_v1`, several key v3 pools are nearly tapped out ([MANTIS50_TRAINING_PLAN.md](../MANTIS50_TRAINING_PLAN.md)):

| Pool | 2B allocation | Max physical pool used | Risk |
|---|---:|---:|---|
| `Loop Fuel` | 88M | **88.3%** | Also reuses Stage-2 Path A release; Path A revisits pretraining examples |
| `PrOntoQA` | 92M | **83.7%** | Leaves <17% headroom for >2B or heavier rule mixes |
| `Paired Lua execution` | 54M | **83.4%** | Tight ceiling if increasing Lua execution share |
| `FineMath` | 368M | **73.6%** | Expandable via `finemath-4plus` / `infiwebmath-4plus` ([subset selection](../docs/pretraining_subset_selection.md)) |
| `StarCoder Lua` | 174M | **69.6%** | Needs dialect audit (Lua 5.4 vs Roblox/WoW/Neovim boilerplate) |
| `Lua OSS` | 10M (`0.5%`) | **68.3%** | Squeezed to 0.5% solely by its 14.65M cap while MBPP-Lua sits at `0–3/100` |

**Concrete data upgrades for `pretrain_v2`:**
1. **Expand clean Lua 5.4 source + unit tests (`lua_oss`)** by ~40–50M distinct tokens (per [pretraining_subset_selection.md](../docs/pretraining_subset_selection.md)) and audit `lua_starcoder` for non-5.4 dialect noise before raising `lua_oss` back toward `2–3%`.
2. **Keep Stage-2 `Loop Fuel` disjoint from pretraining `Loop Fuel`.** Reserve fresh synthetic Loop Fuel seeds/families for `sft_v1/reasoning` (Path A) so Stage 2 teaches generalization rather than revisiting examples already consumed at `88.3%` during 2B pretraining.
3. **Test a broader `synth` reallocation if the 2pp pilot succeeds.** `synth` currently uses `148M` tokens at 2B (`7.5%` / `7%`), larger than `Science` (`112M`) or `PrOntoQA` (`92M`). Keep the clean 2pp pilot in [training_curriculum_v1.md](training_curriculum_v1.md) first (1pp schemas/tables/logs + 1pp verified state transitions); if it beats `pretrain_v1`, test moving 3–4pp out of `synth` into schemas, state transitions, and executable Lua functions with assertions.
4. **Ablate cooldown-only `OpenFrontier` (`0% → 7%`).** Either blend `1–2%` during the stable phase (avoiding a cooldown-only distribution shock on a domain omitted from weighted validation loss) or verify in a 100M ablation that `OpenFrontier` improves downstream math/reasoning.
5. **Clean continuous-stream EOS masking on fresh `pretrain_v2` shards.** Fixing the `828,612` scored EOS inputs on continuous streams ([MANTIS50_TRAINING_PLAN.md](../MANTIS50_TRAINING_PLAN.md)) is safe once breaking `v1` replay parity.

### Run the 8K tokenizer refit pilot *before* repacking for 2B

Per [docs/mantis_tokenizer.md](../docs/mantis_tokenizer.md), refitting an 8,192-token BPE on the Mantis mix saves **4.96% of text tokens** overall (**29.7%** on PrOntoQA pairs, **11.7%** on Loop Fuel, **7.1%** on FineMath) at **zero added parameters**. Fresh `pretrain_v2` / `2B` is the only clean window to adopt a new vocabulary without invalidating donor checkpoints.
- Run the matched 100M Raptor tokenizer pilot (scoring **bits per UTF-8 byte**, renamed rules, paired Lua, and throughput) **before** packing `pretrain_v2` shards or launching `Raptor-Asymmetric` / `2B` runs.
- Keep `pretrain_v1` shards and existing 1B checkpoints pinned to the current tokenizer (`de370561…a16d`).

---

## 6. Recommended execution order before any 2B commitment

1. **Trainer hygiene (no GPU cost):** Implement zero-centered + warmup-boosted `load_balance_eta`, `E × load_max` logging, 3-domain validation routing diagnostics, `ckpt_pre_growth.pt`, depth-conditional `C=12` checkpointing, and CLI `--retry-nonfinite`. Verify with unit tests and a 93-step warmup audit (target: `0` dead experts after step 30, `rel_load_max < 4.0`).
2. **Gate 1 — 100M tokenizer pilot (~1 hr/arm):** Current 8K BPE vs refitted 8K BPE on ordinary Raptor (bits/byte + Path A renamed rules & paired Lua). Freeze the winning tokenizer for all `pretrain_v2` runs.
3. **Gate 2 — 100M schedule & data pilot (~1 hr/arm):** Compare `pretrain_v1` baseline against (a) `pretrain_v2` depth schedule (`C=6 → 6/9 → 6/9/12`) + warmup balancer, and (b) `pretrain_v2` data mix (`synth` → schemas/state transitions + clean Lua 5.4 + `OpenFrontier` check). Score both raw losses and short Path A learning curves (0 / 25 / 50 / 100%) on paired Lua, 1–5 hop rules, and tool/state probes.
4. **Gate 3 — Architecture screening (`Prime top-4` vs `Raptor` vs `Raptor-Asymmetric`):** Only after confirming `100M + Path A` clears the long-rule floor under `pretrain_v2`, run `Prime top-4`, `Raptor 32/32`, `Raptor-A48`, and `Raptor-B48` (and fold in `Raptor-Split` if its raw-1B Path A trial succeeded).
5. **Fresh 2B run:** Launch the winning architecture on the locked `pretrain_v2` tokenizer, mix, and schedule with disjoint Stage-2 Loop Fuel pools reserved for Path A.

---

## Implementation checklist

- [x] Add zero-centered `load_balance_bias`, warmup-boosted `load_balance_eta` (`5e-3 → 1e-3`), and bank-relative peak load `E × load_max` to [models/trapdoor24/model.py](../models/trapdoor24/model.py) and [models/mantis50/training.py](../models/mantis50/training.py); rerun the 93-step warmup audit via [queues/mantis_raptor_v2_warmup_check.yaml](../queues/mantis_raptor_v2_warmup_check.yaml) on GPU to confirm expert collapse is eliminated.
- [x] Extend `validate()` in [models/mantis50/training.py](../models/mantis50/training.py) to log routing diagnostics on fixed `prose_dclm`, `lua_exec`, and `prontoqa` batches.
- [x] Add `pretrain_v2` progressive depth schedule (`6 → 6/9 → 6/9/12`), `ckpt_pre_growth.pt` WSD branching, horizon-scaled `ema_decay`, depth-conditional `C=12` activation checkpointing, `mask_all_eos_transitions`, and CLI `--retry-nonfinite` / `--pretrain-v2`.
- [x] Add Phase 2 tokenizer refit + bits-per-UTF-8-byte evaluator ([scripts/build_mantis_tokenizer_v2.py](../scripts/build_mantis_tokenizer_v2.py), [queues/mantis_raptor_tokenizer_v2_build.yaml](../queues/mantis_raptor_tokenizer_v2_build.yaml)) and Lua 5.4 dialect / Loop Fuel disjointness / `pretrain_v2` mix tooling ([scripts/prepare_pretrain_v2_data.py](../scripts/prepare_pretrain_v2_data.py)).
- [ ] Run the 93-step GPU warmup audit ([queues/mantis_raptor_v2_warmup_check.yaml](../queues/mantis_raptor_v2_warmup_check.yaml)) and the matched 100M 8K tokenizer refit pilot (bits/byte + renamed-rule transfer) to freeze the `pretrain_v2` vocabulary before repacking shards.
- [ ] Expand clean Lua 5.4 (`lua_oss`) and generate disjoint Stage-2 `Loop Fuel` seeds; audit `lua_starcoder` dialect mix and ablate cooldown-only `OpenFrontier`.
- [ ] Run the matched 100M `pretrain_v2` pilot ([queues/mantis_raptor_pretrain_v2_pilot_100m.yaml](../queues/mantis_raptor_pretrain_v2_pilot_100m.yaml), with Path A learning curves at 0 / 25 / 50 / 100%) and `Prime top-4` control before scheduling any 2B run.
