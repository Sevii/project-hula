# Project Hula

**Tiny, heavily looped transformers (`16M–50M` parameters) designed from scratch to train in hours on a single consumer GPU.**

Project Hula is an open research repository exploring how far we can push weight-tied, recurrent ("looped") transformer architectures under a tight single-GPU budget. Every model in this repository is built end-to-end—architecture, training curriculum, custom CUDA kernels, post-training pipeline, causal ablations, and mechanistic diagnostics—so we can test new looping ideas against FLOP-matched controls in an afternoon rather than a month.

---

## Our Approach

Rather than scaling parameter counts upward, Project Hula asks how much reasoning, program execution, and spatial memory we can pack into **tiny models (`32–100 MiB` in BF16)** by spending **latent compute across depth** at inference time:

1. **Fast single-GPU iteration:** Every architecture targets `1B` pretraining tokens in roughly **`1.5–3.5` hours** on a single 16 GB consumer GPU (`NVIDIA GeForce RTX 5070 Ti`), with built-in VRAM/throughput preflight gates (`bench.py`) before every long run. See **[docs/guides/hardware.md](docs/guides/hardware.md)** for full workstation specs, storage layout, and remote job queue setup.
2. **Iterative architectural evolution:** We treat each model as a clean scientific hypothesis built directly on measured bottlenecks from the previous generation:
   - **Dense two-pass looping** (`Loop30`, `Gecko-50M`) and **active finite-difference probing** (`ProbeLoop-50M`)
   - **Cross-loop delta-routed Micro-MoE** (`Shrew-16M`) so tokens switch specialists across laps
   - **Fixed-KV Causal Memory Latch + 4-lane `mHC` Burrow** (`Trapdoor-24M`), keeping KV cache fixed at `12 MiB` at `T=2,048` and enabling exact zero-loop prompt prefill
   - **Two-Gear alternating loops** (`Mantis-Turbo`) pairing fetch/route (`Gear A`) with signed inter-lane peer comparison (`Gear B`), and **once-per-token FiLM specialists** (`Kestrel-25M`)
   - **Controlled 50M scaling ablations** (`Mantis-Prime`, `Mantis-Hive`, `Mantis-Raptor`) trained on the exact same `1B` v3 data stream and seed
3. **Custom Blackwell (`sm_120`) CUDA kernels:** Exotic looped primitives (Sinkhorn `mHC`, micro-MoE decode, `CompareLanes`, fused FiLM-SwiGLU) are often launch-bound in eager PyTorch. We write verified `torch.library.custom_op` CUDA kernels (`3×–20×` isolated speedups, `0` `compute-sanitizer` errors) so custom designs run at real hardware speed. See **[docs/guides/kernel_authoring.md](docs/guides/kernel_authoring.md)**.
4. **Silent reasoning & verifiable post-training:** Our post-training stack combines **Loop-Fuel** (leakage-free synthetic implicit chain-of-thought with progressive trace dropping), **M5 plain-prompt alignment SFT**, **verifiable Lua 5.4 WebAssembly RLOO**, and **counterfactual twin / full-episode maze rollouts**.
5. **Falsification-first evaluation:** Every model ships with zero-training causal switches (lane collapse, frozen routing, flipped peer differences, memory restrictions), paired changed-input benchmarks (`hula-bench`), and **Model X-Ray** mechanistic diagnostics.

---

## Trained Models

We have trained **10 distinct looped transformer architectures** across `16.6M–50.3M` parameters. Click any mascot or model name to read its full architecture guide, diagrams, results, and quickstart commands.

<table>
  <tr>
    <td align="center" width="20%">
      <a href="models/loop30/README.md">
        <img src="models/loop30/assets/loop30.jpg" width="160" alt="Loop30" /><br />
        <b>Loop30</b>
      </a><br /><sub>29.4M · Gated 2-Pass</sub>
    </td>
    <td align="center" width="20%">
      <a href="models/probeloop50/README.md">
        <img src="models/probeloop50/assets/probeloop50.jpg" width="160" alt="ProbeLoop-50M" /><br />
        <b>ProbeLoop-50M</b>
      </a><br /><sub>50.1M · FP32 Probes</sub>
    </td>
    <td align="center" width="20%">
      <a href="models/gecko50/README.md">
        <img src="models/gecko50/assets/gecko50.jpg" width="160" alt="Gecko-50M" /><br />
        <b>Gecko-50M</b>
      </a><br /><sub>49.2M · Pure 2-Pass</sub>
    </td>
    <td align="center" width="20%">
      <a href="models/shrew16/README.md">
        <img src="models/shrew16/assets/shrew16.jpg" width="160" alt="Shrew-16M" /><br />
        <b>Shrew-16M</b>
      </a><br /><sub>16.6M · Micro-MoE</sub>
    </td>
    <td align="center" width="20%">
      <a href="models/trapdoor24/README.md">
        <img src="models/trapdoor24/assets/trapdoor24.jpg" width="160" alt="Trapdoor-24M" /><br />
        <b>Trapdoor-24M</b>
      </a><br /><sub>24.8M · Latch + mHC</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="20%">
      <a href="models/mantis_turbo/README.md">
        <img src="models/mantis_turbo/assets/mantis_turbo.jpg" width="160" alt="Mantis-Turbo" /><br />
        <b>Mantis-Turbo</b>
      </a><br /><sub>25.7M · Two-Gear</sub>
    </td>
    <td align="center" width="20%">
      <a href="models/kestrel25/README.md">
        <img src="models/kestrel25/assets/kestrel25.jpg" width="160" alt="Kestrel-25M" /><br />
        <b>Kestrel-25M</b>
      </a><br /><sub>25.2M · FiLM Specialists</sub>
    </td>
    <td align="center" width="20%">
      <a href="models/mantis_prime/README.md">
        <img src="models/mantis_prime/assets/mantis_prime.jpg" width="160" alt="Mantis-Prime" /><br />
        <b>Mantis-Prime</b>
      </a><br /><sub>50.1M · 64-Exp Baseline</sub>
    </td>
    <td align="center" width="20%">
      <a href="models/mantis_hive/README.md">
        <img src="models/mantis_hive/assets/mantis_hive.jpg" width="160" alt="Mantis-Hive" /><br />
        <b>Mantis-Hive</b>
      </a><br /><sub>50.3M · Dual Memory</sub>
    </td>
    <td align="center" width="20%">
      <a href="models/mantis_raptor/README.md">
        <img src="models/mantis_raptor/assets/mantis_raptor.jpg" width="160" alt="Mantis-Raptor" /><br />
        <b>Mantis-Raptor</b>
      </a><br /><sub>50.1M · Dual-Routed</sub>
    </td>
  </tr>
</table>

### Model Directory

| Model | Params | Core Architectural Idea | Key Highlights |
| --- | ---: | --- | --- |
| **[Loop30](models/loop30/README.md)** | `29.4M` | First Hula model: `2` in + `4` shared core × `{1, 2}` + `2` out with per-token learned gates and a `+1 MiB` hybrid Pass-2 local KV window. | Beat FLOP-matched 1-pass control on LAMBADA, Synth OOD, and Paired Edit loss; reference `rmsnorm_gate` CUDA kernel (`884 GB/s`). |
| **[ProbeLoop-50M](models/probeloop50/README.md)** | `50.1M` | Tests finite-difference directional probing (`h ± a·u`) in strict IEEE FP32 over a frozen cross-attention context memory `C`. | `3.6×` pointer-chasing jump (`5.5% → 20.0%`), while built-in `scramble_s` / `zero_u` ablations cleanly falsified signed probe feedback and validated fixed-memory recurrence. |
| **[Gecko-50M](models/gecko50/README.md)** | `49.2M` | Minimalist pure looping: `1` stem + `6` shared core × `{1, 2, 3}` + `1` output with zero gates or routing on a 5-domain Lua + PrOntoQA mix. | Cleanly quantified the tradeoff of undifferentiated dense weight tying (`p=2` beat `p=1` by `-0.041` nats and `3×` on PrOntoQA, while FLOP-matched 1-pass won raw LM loss). |
| **[Shrew-16M](models/shrew16/README.md)** | `16.6M` | Heavily looped (`R = 4..12`) 2-block core with `1` shared + `16` delta-routed micro-experts (`h - e`), bounded convex anchor, and dual-exit self-speculation. | Matched 29.4M `Loop30` on prose with `43%` fewer params; `52.4%` lossless self-speculative drafting; `20.36×` custom decode kernel (`192 tok/s` at `R=6`). |
| **[Trapdoor-24M](models/trapdoor24/README.md)** | `24.8M` | Two-stage **Sync → Causal KV Latch → Deep Burrow**: fixed `12 MiB` KV cache, exact `R=0` prompt prefill, `32`-expert Micro-MoE, and `4`-lane Sinkhorn `mHC`. | Established Loop-Fuel `release_v1` + M5 stack: `100%` WASM `lua_plan_to_code`, `100%` `PrOntoQA dev`, `85.5%` unseen-syntax PrOntoQA, `16.22%` `math_lua_v1` (`32/96` diag). |
| **[Mantis-Turbo](models/mantis_turbo/README.md)** | `25.7M` | Flagship Two-Gear loop: pairs Trapdoor's `Gear A` (fetch & route) with `Gear B` (`CompareLanes`: rank-32 peer attention & signed 4-lane writeback, `+820K` params). | **`16.67%`** on `math_lua_v1` (`3/100` GSM8K, `78%` BBH Bool), **`71.25%`** Lua exec record, **`20/20`** Tiny MazeEval & **`34/36`** fresh unseen mazes (`0%` walls); `11.72×` Gear B CUDA kernel (`136 tok/s`). |
| **[Kestrel-25M](models/kestrel25/README.md)** | `25.2M` | Moves sparse MoE outside the loop: `top-4` of `32` specialists run once per token, modulating an L2-resident dense SwiGLU each step via fused **FiLM-SwiGLU**. | **21% faster** 1B pretraining than Mantis-Turbo (`2h 34m`, `6.63 GiB` VRAM); `2.09 ms/tok` CUDA-Graph decode; **`17.00%`** `math_lua_v1` after M5 (`2/100` `mbpp-lua`). |
| **[Mantis-Prime](models/mantis_prime/README.md)** | `50.1M` | 50M clean-scaling baseline: `4` independently weighted Sync blocks + `64` routed Gear A experts + dense Gear B (`12 MiB` KV). | **50M Lua execution leader** (`293/600` complete pairs after Path A, `3/100` `mbpp-lua` after M5) and fastest 50M decode (`~170 tok/s` at `C=9`). |
| **[Mantis-Hive](models/mantis_hive/README.md)** | `50.3M` | 50M dual-memory variant: publishes a second causal KV memory bank after cycle 3 (`14 MiB` total KV) so later tokens read mid-thought latent snapshots. | Highest 50M raw base pilot (`7.44%`, `3/100` `mbpp-lua`), `82/100` BBH Boolean, `17.44%` M5 pilot; causal ablations proved reliance on cross-position cycle-3 snapshots. |
| **[Mantis-Raptor](models/mantis_raptor/README.md)** | `50.1M` | 50M dual-routed variant: splits the 64 experts into **32 in Gear A + 32 in Gear B** (`top-2` in each gear) at identical stored parameters to Prime. | **50M rule-following leader** (`195/200` 1–3 hop pairs, **`83/200`** 4–5 hop pairs — `2.5×` Prime), lowest 50M base loss (`1.896`), and **`33/36`** (`0` walls) unseen maze solves after route training. |

### Follow-Up Experimental Variants (In-Repo)

Building directly on `Mantis-Raptor`, four targeted successor modules are implemented and tested for controlled follow-up experiments (see [docs/model_concepts/mantis_raptor_successor_experiments.md](docs/model_concepts/mantis_raptor_successor_experiments.md)):
- **[Mantis-Raptor-Split](models/mantis_raptor_split/README.md)** — Zero-initialized per-expert Gear B lane write corrections (`+4..196` params)
- **[Mantis-Raptor-Asymmetric](models/mantis_raptor_asymmetric/README.md)** — Parameter-matched `48/16` and `16/48` Gear A / Gear B expert reallocations
- **[Mantis-Raptor-Adaptive](models/mantis_raptor_adaptive/README.md)** — Lightweight 3-class early-exit controller at cycle 6 (`+522..16.8K` params)
- **[Mantis-Raptor-Memory](models/mantis_raptor_memory/README.md)** — Episodic retrieval heads over the last 64 completed interactions (`+131K` params)

Design concepts for future directions (such as [Kestrel-Mantis](docs/model_concepts/kestrel_mantis_concept.md)) live under [`docs/model_concepts/`](docs/model_concepts/).

---

## Benchmark Charts & Key Technical Reports

All four benchmark figures below are generated reproducibly from audited repository scores via [`scripts/make_benchmark_charts.py`](scripts/make_benchmark_charts.py) (both PNG and SVG saved under [`docs/figures/`](docs/figures/)).

### 1. External Reasoning & Code (`math_lua_v1` Pilot Across All 10 Architectures)

![math_lua_v1 Pilot Leaderboard Across All 10 Architectures](docs/figures/benchmark_math_lua_leaderboard.png)

### 2. Controlled 50M Scaling Study (`Mantis-Prime` vs. `Mantis-Hive` vs. `Mantis-Raptor`)

![Mantis-50M Progression and Causal Interventions](docs/figures/benchmark_mantis50_comparison.png)

### 3. Spatial Memory, Latent Loop Depth & Causal Maze Ablations

![Unassisted Maze Solving, Latent Loop Scaling and Causal Circuit Ablations](docs/figures/benchmark_maze_navigation.png)

### 4. Single-GPU Engineering (`RTX 5070 Ti` · Blackwell `sm_120`)

![Custom CUDA Kernel Speedups, Decode Throughput and 1B Pretraining Budget](docs/figures/benchmark_speed_efficiency.png)

### Full Technical Reports & Scorecards

- **[Mantis-Turbo Technical Report](docs/results/mantis_turbo_technical_report.md)** — Full architecture, Blackwell `sm_120` kernels, post-training pipeline, and causal ablations
- **[What We Learned from the Three Mantis-50M Models](docs/results/mantis50_1b_design_comparison.md)** — Head-to-head 1B + Path A + M5 comparison of Prime, Hive, and Raptor with Holm-adjusted McNemar tests and inference interventions
- **[21-Model `math_lua_v1` Pilot Scorecard](docs/results/math_lua_model_comparison.md)** — Cross-architecture comparison on GSM8K, BBH logic, MBPP-Lua (WASM Lua 5.4), and 96 diagnostics
- **[Mantis-Turbo Maze Loop-Fuel & Rollout Results](docs/results/mantis_turbo_maze_results.md)** & **[Raptor Maze Routes v3 (`33/36`)](docs/results/mantis_raptor_maze_routes_v3.md)** — Interactive spatial memory, backtracking, and counterfactual twin verification
- **[Pretraining Scaling Poster (`posters/hula_all_models.png`)](posters/hula_all_models.png)** — Calibrated prose & code bits-per-byte frontier across the first five architectures
- **[Unified Evaluation Harness (`hula-bench`)](docs/guides/benchmarks.md)** — Quick/Mid (`core`), `math-lua`, `instructions`, `maze`, `lm-eval`, and `math500`

---

## Getting Started

### Prerequisites

- **Python `3.12`** managed with [`uv`](https://docs.astral.sh/uv/)
- **NVIDIA CUDA GPU** for training and custom Blackwell (`sm_120`) / Triton kernels (CPU unit tests and reference forward passes run anywhere, including macOS)
- **Rust toolchain** *(optional)* for rebuilding the fast synthetic data generator and shard packer under [`crates/`](crates/)

### Setup & Verification

```bash
# Install Python dependencies
uv sync

# Run the unit test suite (CPU-safe model, data, benchmark, and curriculum tests)
uv run pytest

# Run tests for a specific model package
uv run pytest -v models/mantis_turbo/tests/

# Build optional Rust data utilities (hula-synth, hula-pack)
cargo build --release
```

### Evaluation, Dashboard & Interactive Tools

```bash
# Unified benchmark CLI (core Quick/Mid, math-lua, maze, instructions, compare)
uv run hula-bench --help

# Launch the zero-dependency live Training Dashboard, Model X-Ray (/xray), & Research (/research)
uv run python -m hula.dashboard --runs-dir runs --host 127.0.0.1 --port 8787

# Run deep Model X-Ray diagnostics on any checkpoint (dead neurons, Taylor pruning, head knockout, Jacobian SVD)
uv run python -m shared.inspection.runner --ckpt <path/to/ckpt.pt> --tier deep
```

You can also explore interactive evaluation environments and browser replays in **[`arcade/`](arcade/README.md)** and the **[Maze Simulator](docs/maze_simulator/index.html)**.

---

## Repository Structure

```text
hula/
├── models/           # Self-contained model packages (config, model, kernels, train, eval, bench, tests, assets, README)
│   ├── loop30/       # 29.4M gated 2-pass looped transformer
│   ├── probeloop50/  # 50.1M IEEE-FP32 paired directional-probe recurrent transformer
│   ├── gecko50/      # 49.2M pure 2-pass looped transformer
│   ├── shrew16/      # 16.6M heavily-looped delta-routed Micro-MoE
│   ├── trapdoor24/   # 24.8M Sync -> KV Latch -> 32-expert MoE + 4-lane mHC Burrow
│   ├── mantis_turbo/ # 25.7M Two-Gear (Fetch/Route + CompareLanes) flagship
│   ├── kestrel25/    # 25.2M once-per-token specialists + fused FiLM-SwiGLU loop
│   ├── mantis_prime/ # 50.1M 4-Sync / 64-expert Mantis-50M baseline
│   ├── mantis_hive/  # 50.3M dual-causal-memory Mantis-50M variant
│   ├── mantis_raptor/# 50.1M dual-routed (32/32) Mantis-50M variant (+ split/asymmetric/adaptive/memory variants)
│   └── mantis50/     # Shared 50M pretraining, continuation, and preflight framework
├── shared/           # Model-agnostic blocks, uint16 dataloader, Muon/AdamW, post-training, hula-bench, hula-q, dashboard & X-Ray
├── crates/           # Rust workspace: hula-synth (procedural reasoning tasks) & hula-pack (fast shard packing)
├── maze_loop_fuel/   # Counterfactual maze twins, leakage-free DFS rollouts, RL & Gear B causal probes
├── arcade/           # Interactive browser games, RL environments, and evaluation harness
├── queues/           # Declarative YAML hula-q job manifests for reproducible runs
├── scripts/          # Data builders, audits, Modal launchers, and cross-model evaluation scripts
├── docs/             # Hardware guide, technical reports, concept specs, audits, and kernel guides
└── tests/            # Cross-model and infrastructure pytest suite
```

---

## Custom Training, RL, Mazes & Arcade

Project Hula includes a complete custom training and environment stack built for tiny looped transformers — read the full walkthrough in **[docs/guides/custom_training.md](docs/guides/custom_training.md)**:

- **[Rust Data Synthesis & Packing (`crates/`)](crates/README.md)** — `hula-synth` (deterministic algorithmic, pointer-grid & Lua 5.4 VM traces) and `hula-pack` (parallel `uint16` binpacking, 4-role loss sidecars & lockstep counterfactual twin shards)
- **[Shared Post-Training (`shared/posttrain/`)](shared/posttrain/README.md)** — Model-agnostic PyTorch SFT, verifiable Lua 5.4 WASM RLOO (zero Docker), and strict manifest/tokenizer contracts ([v2 spec](docs/guides/posttrain_v2.md))
- **[Loop-Fuel Progressive Trace-Dropping (`iCoT`)](docs/results/loop_fuel_release_v1_exp6a_results.md)** — 10-family `1.2M`-row audited reasoning curriculum that gradually drops explicit trace steps into silent recurrent loops
- **[Maze Loop-Fuel, Rollouts & Maze RL (`maze_loop_fuel/`)](maze_loop_fuel/README.md)** — Dihedral-deduplicated counterfactual twins, DFS rollouts (`34/36` & `33/36` unseen solves), targeted recovery, 7-way [Maze Reuse](maze_loop_fuel/reuse/README.md), and [online Maze RL](maze_loop_fuel/rl/README.md) (`direct`, `guided`, and unrestricted `lua` policies)
- **[Hula Arcade (`arcade/`)](arcade/README.md)** — 13 deterministic offline/CLI/RL games ([5 twin puzzles](arcade/index.html), [6 games of chance](arcade/chance/README.md), [Expedition](arcade/expedition/README.md), and Maze) with [Arcade Benchmark v1](arcade/benchmark/README.md) and unified [Arcade RL](arcade/rl/README.md)
- **[Targeted Diagnostic Curricula](docs/results/training_curriculum_v1.md)** — Balanced choice permutations, Two Orchards paired exploration, and Podman-sandboxed tool demonstrations

---

## Hardware, Data & Infrastructure Guides

Lower-level workstation details, dataset inventories, and operational runbooks live in dedicated docs:

- **[Hardware, Storage & Infrastructure](docs/guides/hardware.md)** — Reference RTX 5070 Ti workstation specs, storage layout (`trainingdata/` vs `hula_shards/`), custom corpora, `hula-q` remote queue, and dashboard setup
- **[Training Data Inventory & Formats](docs/guides/trainingdata.md)** — Token counts, shard manifests, tokenizers, and packing formats
- **[Custom Kernel Authoring Guide](docs/guides/kernel_authoring.md)** — Blackwell `sm_120` CUDA 13.2 conventions, `torch.library.custom_op` patterns, and 5-stage gatekeeper
- **[Job Queue Runbook (`hula-q`)](docs/guides/queue.md)** — Snapshot-isolated `pueue` execution for local/remote GPU runs
- **[Model X-Ray & Research Dashboard](docs/guides/research.md)** — Activation heatmaps, sparse autoencoder features, and mechanistic diagnostics
