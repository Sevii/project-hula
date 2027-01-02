# Model Pipeline Status — Designed & Unbenchmarked Models

**Last updated:** 31 December 2026  
**Scope:** Every Project Hula architecture designed in [`docs/model_concepts/`](model_concepts/) or implemented in [`models/`](../models/) that does not yet have a completed, published benchmark evaluation in [`docs/results/`](results/). Status cross-checked against local repo files, Modal volumes, and live runs/queues on `popos`.

---

## Executive Summary

| Bucket | Count | Models |
|---|---:|---|
| **1. Pretrained (or Training Now) — Awaiting Benchmarks** | **5** | `Weaver-29M`, `Firefly-27M`, `PistolShrimp-26M`, `Portia-28M` *(training)*, `Termite-35M` *(100M pilot)* |
| **2. Fully Implemented (Code + CUDA Kernels + Queues) — Untrained** | **7** | `Chameleon-38M`, `Cuttlefish-31M`, `Scorpion-32M`, `Sidewinder-36M`, `Bombardier-30M`, `Archerfish-33M`, `Osprey-50M` |
| **3. Implemented Variants / Packages — Untrained** | **5** | `Mantis-Raptor-Adaptive`, `Mantis-Raptor-Split`, `Mantis-Raptor-Memory`, `Mantis-Raptor-Asymmetric`, `Gemma-48M` |
| **4. Concept-Only Specifications (Unimplemented)** | **9** | Active (`5`) · `Kestrel-Mantis`, `Badger-48M`, `Trace-50M`, `Latent-50M`, `LoopLong-50` · Superseded (`3`) · `Kestrel-38M`, `Mantis-36M`, `Loop-50` · Shelved (`1`) · `Antlion-42M` |
| **5. Raw Evals on `popos` — Needs `docs/results/` Writeup** | **0** | *(Cleared — `Nautilus-24M` and `Kestrel-50M` reports now published)* |

---

## 1. Trained (or Actively Training) — Awaiting Benchmarks

Models that already have GPU preflight and training artifacts (`100M` or `1B`), but **no downstream paired benchmarks** (`PrOntoQA`, `600` paired `lua_exec`, `reading_twins`, `math_lua_v1`, kill-switch ablations, or Stage-2 Path A / M5) yet.

| Model (`arch`) | Exact Params | Depth Triple | Mechanism | Training Status (as of 31 Dec 2026) | What Is Missing / Next Action | Key Links |
|---|---:|---|---|---|---|---|
| **`Weaver-29M`** (`weaver29`) | `28,344,556` | `(6, 9, 12)` | Lookup-free 8-group FSQ discrete micro-opcode tape (`4^4=256` codes/group) + cached-KV tape reader (`tape_ops.cu`) | **1B Pretrain Done** (Modal H100, `nextgen_1b_v1`, `3h 06m`, **`val_loss = 1.8569` EMA C9** / `1.8569` raw, `0` retries — new `nextgen_1b_v1` 1B record). Pulled locally to `runs/weaver29/weaver29_1b_h100_v1/`. | Run downstream evals (paired `lua_exec`, `prontoqa`, `reading_twins`, OOD `C=18..28`), FSQ kill-switches (`continuous_bypass`, `corrupt_tape_step`), and Stage-2 Path A / CTC X-Ray / M5. | [Code](../models/weaver29/) · [MODAL.md](../models/weaver29/MODAL.md) · [Spec](model_concepts/next_gen_20_40m_looping_concepts.md) |
| **`Firefly-27M`** (`firefly27`) | `27,144,888` | `(6, 9, 12)` | Rank-32 Kuramoto phase oscillators + unitary 2×2 rotations + NoPE phase cross-attn (`kuramoto_ops.cu`) | **1B Pretrain Done** (Modal H100, `nextgen_1b_v1`, `3h 36m`, `val_loss = 1.9121` EMA C9 / `1.9119` raw, `0` retries). Pulled locally to `runs/firefly27/firefly27_1b_h100_v1/`. | Run downstream evals (paired `lua_exec`, `prontoqa`, `reading_twins`, OOD `C=18..30`), phase kill-switches (`zero_nope_phase`, `uncoupled`, `scramble_theta`), and Stage-2 Path A / M5. | [Code](../models/firefly27/) · [MODAL.md](../models/firefly27/MODAL.md) · [Spec](model_concepts/next_gen_20_40m_looping_concepts.md) |
| **`PistolShrimp-26M`** (`pistolshrimp26`) | `26,355,776` | `(8, 12, 16)` | Inverted prefill-heavy `32`-piston world state (`0.53 MiB` KV) + fast `R=0` decode (`piston_ops.cu`) | **1B Pretrain Done** (`popos` RTX 5070 Ti, `nextgen_1b_v1`, `6h 20m`, `val_loss = 2.6322`). Artifacts on `popos`: `runs/pistolshrimp26/pistolshrimp26_nextgen1b_1b_v1/`. | Run downstream evals, measure `B=1` decode tok/s vs. `600+ tok/s` target, run piston kill-switches, and diagnose high `2.632` val loss before Stage 2. | [Code](../models/pistolshrimp26/) · [1B Queue](../queues/nextgen_1b_v1_pistolshrimp_nautilus_1b.yaml) · [Spec](model_concepts/next_gen_20_40m_looping_concepts.md) |
| **`Portia-28M`** (`portia28`) | `28,247,401` | `(4, 6, 8)` | Multi-token `W=8` lookahead canvas & block decoding (`canvas_ops.cu`) | **1B Pretrain Running on `popos`** (`portia28_nextgen1b_1b_v1`, preflight passed, step `5,650 / 19,837` = `185.1M` tok, `80.1k pos/s`, `6.0 GiB` VRAM). Final EMA eval queued behind it. | Wait for `1B` + queued `eval_final_ema` to finish, then benchmark paired `lua_exec`, `mbpp-lua` / `gsm8k` lookahead, block-decode speedup, and Stage-2 Path A. | [Code](../models/portia28/) · [1B Queue](../queues/portia28_nextgen1b_1b.yaml) · [Spec](model_concepts/next_gen_20_40m_looping_concepts.md) |
| **`Termite-35M`** (`termite35`) | `34,718,480` | `(6, 8, 10)` | `4×4`×`128` toroidal spatial cellular automaton (`0` MoE dispatch, `torus_ops.cu`) | **Preflight + 100M Pilot Done** (`popos`): RTX 5070 Ti preflight passed ([audit](audits/termite35_preflight_custom_v1.json), `8.22 GiB` reserved, `245 tok/s` decode); `termite35_nextgen1b_pilot_100m_v1` done (`val_loss = 2.2874`, `41.8 min`). | Run pilot downstream eval + kill-switches (`sever_channels`, `mean_field`, `zero_dark_cells`) to decide promotion to `1B` (`nextgen_1b_v1`). | [Code](../models/termite35/) · [Preflight Audit](audits/termite35_preflight_custom_v1.json) · [Pilot Queue](../queues/termite35_nextgen1b_pilot_100m.yaml) |

---

## 2. Fully Implemented Next-Gen Models (`28M–38M`) — Untrained & Unbenchmarked

All seven architectures below are **build-complete in [`models/`](../models/)**: each has config, model, trainer, preflight script, custom CUDA kernels (`*.cu`), unit tests, CPU reference gate (`scripts/check_<arch>.py`), and RTX 5070 Ti preflight + `100M` pilot queues in [`queues/`](../queues/). **None has executed a GPU preflight, training run, or benchmark yet.**

| Wave | Model (`arch`) | Exact Params | Depth Triple | Core Mechanism & Custom CUDA Kernel | Readiness Artifacts | Next Action |
|---:|---|---:|---|---|---|---|
| **1** | **`Chameleon-38M`** (`chameleon38`) | `38,272,154` | `(6, 9, 12)` | Chebyshev depth-conditioned continuous weight basis (`cheb_ops.cu`) — untied stage specialization with dialable depth `L` | [Code](../models/chameleon38/) · [CPU Check](../scripts/check_chameleon38.py) · [Preflight](../queues/chameleon38_preflight.yaml) · [Pilot](../queues/chameleon38_pilot_100m.yaml) | Submit `chameleon38_preflight.yaml` → `100M` pilot ([Wave-1 batch](../queues/nextgen_1b_v1_wave1_pilots.yaml)) |
| **2** | **`Cuttlefish-31M`** (`cuttlefish31`) | `31,230,772` | `(6, 9, 12)` | Prompt-compiled `4×64×64` fast-weight Delta-Householder operators (`M²`/`M⁴`) for swaps & pointer chasing (`householder_ops.cu`) | [Code](../models/cuttlefish31/) · [CPU Check](../scripts/check_cuttlefish31.py) · [Preflight](../queues/cuttlefish31_preflight.yaml) · [Pilot](../queues/cuttlefish31_pilot_100m.yaml) | Run `cuttlefish31_preflight.yaml` → `100M` pilot (or Modal H100 `1B`) |
| **2** | **`Scorpion-32M`** (`scorpion32`) | `32,191,977` | `(6, 9, 12)` | Dual-hypothesis adversarial verifier (`h⁺/h⁻` + `Attn_neg`) targeting loop confirmation bias & edited-fact reading (`adversarial_ops.cu`) | [Code](../models/scorpion32/) · [CPU Check](../scripts/check_scorpion32.py) · [Preflight](../queues/scorpion32_preflight.yaml) · [Pilot](../queues/scorpion32_pilot_100m.yaml) | Run `scorpion32_preflight.yaml` → `100M` pilot |
| **3** | **`Sidewinder-36M`** (`sidewinder36`) | `36,281,216` | `S = 4` (`R = 8`) | Pipelined `M=4` diagonal wavefront amortizing `R=8` quality at `R=2` single-stream latency (`wavefront_ops.cu`) | [Code](../models/sidewinder36/) · [CPU Check](../scripts/check_sidewinder36.py) · [Preflight](../queues/sidewinder36_preflight.yaml) · [Pilot](../queues/sidewinder36_pilot_100m.yaml) | Run `sidewinder36_preflight.yaml` → `100M` pilot + `B=1` latency bench |
| **4** | **`Bombardier-30M`** (`bombardier30`) | `29,522,744` | `(4, 6, 8)` | Energy-based gradient-descent verifier inside the loop for monotonic OOD depth descent (`energy_ops.cu`) | [Code](../models/bombardier30/) · [CPU Check](../scripts/check_bombardier30.py) · [Preflight](../queues/bombardier30_preflight.yaml) · [Pilot](../queues/bombardier30_pilot_100m.yaml) | Run `bombardier30_preflight.yaml` (verify `≤12 GiB` VRAM gate with `create_graph`) → `100M` pilot |
| **4** | **`Archerfish-33M`** (`archerfish33`) | `32,308,929` | `(4, 6, 8)` | `P=8` sequential Monte Carlo (SMC) particle loop targeting greedy mode collapse & branching search (`smc_ops.cu`) | [Code](../models/archerfish33/) · [CPU Check](../scripts/check_archerfish33.py) · [Preflight](../queues/archerfish33_preflight.yaml) · [Pilot](../queues/archerfish33_pilot_100m.yaml) | Run `archerfish33_preflight.yaml` (verify `mb=1` VRAM gate) → `100M` pilot |
| **LC** | **`Osprey-50M`** (`osprey50`) | `50,068,592` | `(6, 9, 12)` | 32K long-context two-gear Raptor (`1K` local windows, `37 MiB` ring KV, `base=1e6` global RoPE, explicit `<work>` + native CUDA ROLM `rolm_ops.cu`) | [Code](../models/osprey50/) · [Schedule](../plans/osprey50_training_schedule.md) · [Preflight](../queues/osprey50_preflight.yaml) · [8K Pilot](../queues/osprey50_pilot_8k.yaml) · [32K Ladder](../queues/osprey50_scratch_32k.yaml) | Run `osprey50_pilot_8k.yaml` (data + 16 GB preflight + Raptor-donor 8K pilot + decision gate) |

*Design spec & shared build contract for all 12 Next-Gen models: [next_gen_20_40m_looping_concepts.md](model_concepts/next_gen_20_40m_looping_concepts.md) · Unified training & promotion plan: [nextgen_1b_pretrain_plan.md](../plans/nextgen_1b_pretrain_plan.md).*

---

## 3. Implemented Variants & Experimental Packages — Untrained & Unbenchmarked

Packages implemented in [`models/`](../models/) outside the 12-model Next-Gen lineup that have **zero GPU training or benchmark runs yet**.

| Model (`arch`) | Exact Params | Mechanism / Hypothesis | Current Implementation State | Next Action | Links |
|---|---:|---|---|---|---|
| **`Mantis-Raptor-Adaptive`** (`mantis_raptor_adaptive`) | `50,069,114` – `50,085,395` | 3-class cycle-`6 → 9` early-exit controller (`scalar`, `linear`, `mlp`) using `521` static + `5→6` dynamical features on frozen Raptor | **Implemented + Tested** (`config.py`, `model.py`, `fit.py`, tests, 2 queue YAMLs). Zero GPU runs yet. | Run fast offline oracle audit & controller fit on frozen Raptor M5 / Path A (`mantis_raptor_adaptive_experiment.yaml`). | [Code](../models/mantis_raptor_adaptive/) · [Spec](model_concepts/mantis_raptor_adaptive_concept.md) · [Queue](../queues/mantis_raptor_adaptive_experiment.yaml) |
| **`Mantis-Raptor-Split`** (`mantis_raptor_split`) | `50,068,596` – `50,068,788` | Zero-init Gear B write corrections (`+4..196` params) letting dense + routed experts write to distinct lanes | **Implemented + Tested** (`fork.py`, `train.py`, `preflight.py`, tests, 2 queue YAMLs). Zero GPU runs yet. | Fork raw 1B Raptor donor (`models.mantis_raptor_split.fork`) and run matched Path A Lua comparison (`mantis_raptor_split_1b_pathA_compare.yaml`). | [Code](../models/mantis_raptor_split/) · [Spec](model_concepts/mantis_raptor_split_concept.md) · [Queue](../queues/mantis_raptor_split_1b_pathA_compare.yaml) |
| **`Mantis-Raptor-Memory`** (`mantis_raptor_memory`) | `50,199,771` | 64-entry 4-head QK-normed episodic action/outcome memory (`+131K` params, `16 KiB` KV) with null slot & log-age recency | **Implemented + Tested** (`fork.py`, `parser.py`, `train.py`, tests, 1 queue YAML). Zero GPU runs yet. | Fork Path A EMA (`mantis_raptor_memory_fork.yaml`) and test against matched Maze rollout/pairs control on delayed decisions. | [Code](../models/mantis_raptor_memory/) · [Spec](model_concepts/mantis_raptor_memory_concept.md) · [Queue](../queues/mantis_raptor_memory_fork.yaml) |
| **`Mantis-Raptor-Asymmetric`** (`mantis_raptor_asymmetric`) | `50,068,592` | Reallocate Raptor's 64 routed experts (`48/16` and `16/48` Gear A/B) at fixed params/FLOPs with zero-centered balancing | **Implemented + Tested** (`train.py`, `preflight.py`, tests, 2 queue YAMLs). Zero GPU runs yet. | Run `mantis_raptor_asymmetric_preflight.yaml` → matched `100M` fresh pilots (`mantis_raptor_asymmetric_pilot_100m.yaml`). | [Code](../models/mantis_raptor_asymmetric/) · [Spec](model_concepts/mantis_raptor_asymmetric_concept.md) · [Queue](../queues/mantis_raptor_asymmetric_pilot_100m.yaml) |
| **`Gemma-48M`** (`gemma48`) | `47,980,548` | Native-width (`d=1,536`, `d_ff=6,144`) 4-pass shared Gemma-4-E2B layer-0 block (`95.23%` exact donor weight copy) | **Partial Implementation**: `config.py`, `model.py`, `donor.py` + CPU initialization audit done ([audit](audits/gemma48_initialization_probe_v1.json)). **Missing:** trainer, unit tests, and Modal/queue runner. | Add unit tests + Modal 100M H100 runner and execute the 4-arm Loop30 vs. Gemma-48M scratch/copied screen (`L-S`, `L-F`, `G-S`, `G-F`). | [Code](../models/gemma48/) · [Spec](model_concepts/gemma48_concept.md) · [Plan](../plans/loop30_gemma48_100m.md) · [Init Audit](audits/gemma48_initialization_probe_v1.json) |

*Master selection rationale for the 4 Raptor successor variants: [mantis_raptor_successor_experiments.md](model_concepts/mantis_raptor_successor_experiments.md).*

---

## 4. Concept-Only Specifications (Unimplemented)

Architectures specified in [`docs/model_concepts/`](model_concepts/) with **no package in [`models/`](../models/)** and no training runs.

### 4A. Active Unbuilt Concepts

| Model | Target Params | Core Idea | Current Artifacts | Notes / Dependencies |
|---|---:|---|---|---|
| **`Kestrel-Mantis`** | `26,029,824` | Hybrid: Kestrel-25M FiLM Gear A (once-per-token experts) + Mantis-Turbo `CompareLanes` Gear B | [Spec](model_concepts/kestrel_mantis_concept.md) · [CPU Check](../scripts/check_kestrel_mantis.py) | Largely tested at 50M scale via `Kestrel-50M` (which adds Dual-Gear FiLM + `CompareLanes`); 26M hybrid package itself was never built. |
| **`Badger-48M`** | `~48M` | Persistent causal latent-carry tunnel (Gated DeltaNet/GLA carry across emitted tokens) for multi-token Lua & GSM8K synthesis | [Spec](model_concepts/trapdoor24_successors.md) | Targets multi-token planning where per-token Burrow reset stalls `mbpp-lua`; complements `Portia-28M`'s `W=8` lookahead canvas. |
| **`Trace-50M`** | `51,393,024` | Conventional 12-layer dense decoder trained explicitly on text scratchpad / chain-of-thought traces | [Spec](model_concepts/trace50_cot_model_spec.md) | Explicit-CoT control baseline for comparing against latent recurrence (`Latent-50M` and looped models). |
| **`Latent-50M`** | `51,458,560` | Coconut-style 8-position continuous latent feedback adapter (`B_φ(h_r)`) on top of `Trace-50M` | [Spec](model_concepts/latent50_continuous_reasoning_spec.md) · [Config](model_concepts/latent50_config.json) | Blocked on implementing `Trace-50M` first. |
| **`LoopLong-50`** | `50,311,040` | 32K-context looped model (`6` local 1K-window + `1` global block repeated `1–2×`, 16K vocab, RoPE `1e6`) | [Spec](model_concepts/loop50_long_context_concept.md) | Long-context branch; requires 32K packed corpus & long-context eval harness ([long_context_benchmarks.md](../plans/long_context_benchmarks.md)). |

### 4B. Superseded or Empirically Shelved Concepts (Track Only — Do Not Duplicate)

| Model | Target Params | Status | Rationale & Evidence |
|---|---:|---|---|
| **`Antlion-42M`** | `~42M` | **Shelved (Falsified)** | Writable associative Burrow KV slots failed controlled 4-arm ablation (`0.00 pp` lift on Reset-V test, `+48.3%` decode latency) — see [trapdoor24_slot_ablation_results.md](results/trapdoor24_slot_ablation_results.md). Do not build. |
| **`Kestrel-38M`** | `37,793,456` | **Superseded** | CPU reference checked ([check_kestrel38.py](../scripts/check_kestrel38.py)); superseded by built & trained `Kestrel-25M` and `Kestrel-50M` ([kestrel38_concept.md](model_concepts/kestrel38_concept.md)). |
| **`Mantis-36M`** | `~36M` | **Partially Realized** | Two-gear `CompareLanes` mechanism built and benchmarked in `Mantis-Turbo` (`25.65M`) and `Mantis-50M`; `6`-lane `mHC` + Loop-Fuel depth-supervised halting remains unbuilt ([trapdoor24_successors.md](model_concepts/trapdoor24_successors.md)). |
| **`Loop-50`** & **`ProbeLoop-30`** | `49.16M` / `~30M` | **Superseded** | Early 2-pass dense / probe concepts ([loop50_concept.md](model_concepts/loop50_concept.md), [probeloop30_concept.pdf](model_concepts/probeloop30_concept.pdf)) superseded by trained & benchmarked `Loop30`, `ProbeLoop-50M`, and `Gecko-50M`. |

---

## 5. Trained & Raw-Evaluated on `popos` — Needs Published `docs/results/` Report

*(Currently empty — both `Nautilus-24M` and `Kestrel-50M` now have published 1B + post-training reports in [`docs/results/`](results/) and audit bundles in [`docs/audits/`](audits/).)*

---

## Reference: Already Trained & Benchmarked Models (12 Published)

For completeness, every other architecture in [`models/`](../models/) already has completed training runs and published benchmark reports in [`docs/results/`](results/):

- **`Kestrel-50M`** (`models/kestrel50/`) — [kestrel50_1b_results.md](results/kestrel50_1b_results.md) (`1B mantis50_v1` `1.9251` EMA + Path A v2 + M5 SFT v2 + Lua RLOO v2 + Maze RL v2), [kestrel50_qwen_300m.md](results/kestrel50_qwen_300m.md)
- **`Nautilus-24M`** (`models/nautilus24/`) — [nautilus24_1b_results.md](results/nautilus24_1b_results.md) (`1B nextgen_1b_v1` `1.8739` EMA + 800M STE diagnosis + Path A + M5 SFT + Lua RLOO + Maze RL)

- **`Loop30`** (`models/loop30/`) — [loop30_results.md](model_concepts/loop30_results.md), [loop30_stage0_300m_v2.md](results/loop30_stage0_300m_v2.md)
- **`ProbeLoop-50M`** (`models/probeloop50/`) — [probeloop50_results.md](results/probeloop50_results.md)
- **`Gecko-50M`** (`models/gecko50/`) — [gecko50_results.md](results/gecko50_results.md)
- **`Shrew-16M` / `RouteLoop-16M`** (`models/shrew16/`) — [shrew16_results.md](model_concepts/shrew16_results.md), [shrew16_sft_v9_results.md](results/shrew16_sft_v9_results.md)
- **`Trapdoor-24M`** (`models/trapdoor24/`) — [trapdoor24_sft_v9_results.md](results/trapdoor24_sft_v9_results.md), [trapdoor24_rloo_results.md](results/trapdoor24_rloo_results.md), [loop_fuel_release_v1_exp6a_results.md](results/loop_fuel_release_v1_exp6a_results.md)
- **`Mantis-Turbo`** (`models/mantis_turbo/`) — [mantis_turbo_technical_report.md](results/mantis_turbo_technical_report.md), [mantis_turbo_maze_results.md](results/mantis_turbo_maze_results.md)
- **`Kestrel-25M`** (`models/kestrel25/`) — [kestrel25_1b_v2_results.md](results/kestrel25_1b_v2_results.md), [kestrel25_v2_posttraining_results.md](results/kestrel25_v2_posttraining_results.md)
- **`Mantis-Prime`** (`models/mantis_prime/`) — [mantis_prime_1b_benchmarks.md](results/mantis_prime_1b_benchmarks.md), [mantis_prime_1b_posttrain_benchmarks.md](results/mantis_prime_1b_posttrain_benchmarks.md), [mantis50_1b_design_comparison.md](results/mantis50_1b_design_comparison.md) *(note: `top4` 1B variant also completed & raw-benchmarked on `popos`)*
- **`Mantis-Hive`** (`models/mantis_hive/`) — [mantis_hive_raptor_1b_posttrain_benchmarks.md](results/mantis_hive_raptor_1b_posttrain_benchmarks.md), [mantis50_1b_design_comparison.md](results/mantis50_1b_design_comparison.md)
- **`Mantis-Raptor`** (`models/mantis_raptor/`) — [mantis_hive_raptor_1b_posttrain_benchmarks.md](results/mantis_hive_raptor_1b_posttrain_benchmarks.md), [mantis50_1b_design_comparison.md](results/mantis50_1b_design_comparison.md), [mantis_raptor_maze_routes_v3.md](results/mantis_raptor_maze_routes_v3.md)

*(Shared infrastructure package [`models/mantis50/`](../models/mantis50/) is the common trainer/data/config base for Prime, Hive, Raptor, Kestrel-50M, and Next-Gen models, not a separate model.)*
