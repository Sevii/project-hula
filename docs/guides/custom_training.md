# Custom Training, RL, Mazes & Arcade Guide

Project Hula trains tiny (`16M–50M`) heavily looped transformers from scratch using a custom end-to-end training stack built around four core principles:

1. **Counterfactual pairs everywhere** — Change one premise, variable, or earlier turn so the required answer flips; a model only gets credit when it solves **both** sides, defeating single-letter or compass-direction shortcuts.
2. **Progressive trace-dropping ("Loop-Fuel" iCoT)** — Teach multi-step reasoning with explicit compact traces first, then gradually drop trace steps so the computation moves silently inside the recurrent loop.
3. **Fast, deterministic, zero-Docker sandboxes** — Verify Lua 5.4 code execution, unit tests, and reusable game policies inside a pinned WebAssembly Lua 5.4 VM (`lua.wasm`) and pure-Python simulators with strict dihedral-symmetry holdout auditing.
4. **Leave-one-out RL (`RLOO` / `REINFORCE`)** — Optimize both direct token actions and complete generated Lua programs with exact sampling-to-replay log-probability parity checks and zero-gradient skipping on tied groups.

---

## End-to-End Pipeline

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  1. RUST SYNTHESIS & PACKING  (crates/)                                      │
│     • hula-synth: deterministic algorithmic, pointer-grid & Lua 5.4 VM tasks │
│     • hula-pack: parallel uint16 .bin shards, 4-role sidecars, twin packing  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  2. PRETRAINING  (models/<arch>/train.py · shared/)                          │
│     • Muon + AdamW, ordered WSD + EMA depth growth (e.g. C=6 -> 12 -> mix)   │
│     • Intra-document causal masking + 4-role loss weighting (prompt/ans/EOS) │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  3. LOOP-FUEL iCoT & M5 POST-TRAINING  (models/trapdoor24/icot.py ·          │
│                                         shared/posttrain/ · scripts/)        │
│     • Stage 2 Path A: 1.2M-row 10-family iCoT with progressive step dropping │
│     • M5 Alignment SFT: plain-prompt bridge (GSM8K, BBH, Lua 5.4, retention) │
│     • Verifiable Lua 5.4 WASM RLOO: unit-test & execution RL via lua.wasm    │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  4. INTERACTIVE ENVIRONMENTS & ONLINE RL  (maze_loop_fuel/ · arcade/)        │
│     • Maze Loop-Fuel: counterfactual twins, DFS rollouts, recovery & Maze RL │
│     • Hula Arcade: 13 offline/CLI/RL games (5 puzzles, 6 Chance, Expedition, │
│       Maze) + direct-action and reusable Lua-policy REINFORCE/RLOO           │
│     • Targeted Curricula: balanced choices, Two Orchards & Podman tools      │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Rust Data Synthesis & Binary Packing (`crates/`)

Full guide: **[crates/README.md](../../crates/README.md)**

To keep a single consumer GPU fed at `60k–140k tok/s` without Python data bottlenecks, Project Hula includes a two-crate Rust workspace:

- **`hula-synth`** — Deterministically generates strictly disjoint training, `val_id`, `val_ood`, 2D pointer-chasing grids, edit-sensitivity triples, and procedural Lua 5.4 execution traces (`--mode lua-exec --emit-trace`).
- **`hula-pack`** — Parallel `rayon` packer turning `.jsonl` / `.jsonl.zst` into memory-mapped `uint16` `.bin` shards with:
  - **`binpack` mode:** Whole-document packing at exact `T + 1` stride for zero cross-document contamination under intra-document causal masks.
  - **`--emit-roles`:** Emits `uint8` `.role.bin` sidecars (`0=pad, 1=prompt, 2=answer, 3=eos`) so models can upweight answer tokens instead of spending 96% of loss on prompt prose.
  - **`--paired-mode`:** Packs counterfactual `{a, b}` twins in lockstep into `twin_a/` and `twin_b/` shards so both sides appear in the same microbatch.

---

## 2. Loop-Fuel Progressive Trace-Dropping (`iCoT`)

Full design & results: **[Exp 6A (`release_v1` Path A)](../results/loop_fuel_release_v1_exp6a_results.md)** · **[M5 & Exp 6B](../results/m5_and_exp6b_results.md)** · **[`models/trapdoor24/icot.py`](../../models/trapdoor24/icot.py)**

Tiny looped models struggle to learn multi-hop silent reasoning directly from bare prompt→answer pairs, yet full chain-of-thought (CoT) wastes output tokens and lets the model ignore its internal loops. **Loop-Fuel** bridges the two:

1. **10 audited procedural families (`1.2M` rows, `0` eval overlaps):** `lua_exec_trace`, `syllogism_multi_template`, `lua_plan_to_code` (100% WASM verified), `word_math_steps`, `bool_expr_tree`, `order_constraints`, `entity_tracking_swaps`, `pointer_chasing_trace`, `code_trace_to_output`, and `state_automata`.
2. **Three-phase trace-dropping schedule (`Path A`):**
   - **Updates `1–2,500`:** Train with full compact intermediate traces (`d = 0`).
   - **Updates `2,501–7,500`:** Progressively drop leading reasoning steps (`d = 1 .. L`) across the 9 symbolic/code families while keeping `word_math_steps` in compact-trace mode.
   - **Updates `7,501–10,000`:** Direct zero-CoT answers (`90%`) + occasional one-step anchors (`10%`) with EMA (`0.995`) and `25%` general pretraining replay.

**Measured impact:** Lifted `Mantis-Raptor` from `2 → 194/200` on 1–3 hop PrOntoQA pairs and `0 → 81/200` on 4–5 hop pairs, `Trapdoor-24M` to `100%` (`200/200`) WASM `lua_plan_to_code` and `100%` `PrOntoQA dev`, and `Mantis-Turbo` to `71.25%` direct Lua 5.4 execution.

---

## 3. Shared Post-Training: SFT & Verifiable Lua WASM RLOO (`shared/posttrain/`)

Full guide: **[shared/posttrain/README.md](../../shared/posttrain/README.md)** · **[SFT & Lua RL v2 Spec](posttrain_v2.md)**

`python -m shared.posttrain` provides a model-agnostic PyTorch post-training harness (works across every registered Hula architecture via `models.load_model_from_ckpt`):

- **Supervised Fine-Tuning (`sft`):** Strict manifest/tokenizer hashing, `--dry-run` preflight audits, `--diagnostic-16` 16-row overfit sanity checks, chunked cross-entropy, frozen MoE load-balance verification, and exact deterministic `--resume`.
- **Verifiable RLOO (`rloo`):** Supports `--task lua_exec` (strict single-line execution + EOS), `--task lua_sft` (reviewed Lua instruction tasks with mutant-killing test checks), and `--task lua_code` (unit-test passing functions). Runs parallel workers against the pinned WebAssembly Lua 5.4 VM (`data/lua_sft/lua.wasm`)—no Docker required—with `--probe-only` reward-spread checks before committing GPU budget, exact sampling/replay log-prob checks, and KL regularization (`--kl-coeff 0.02`).
- **M5 Alignment SFT + Lua RLOO (`scripts/run_m5_alignment_sft.py`, `scripts/run_m5_rloo_lua.py`):** 1-epoch plain-prompt bridge (`6,600` audited rows) followed by 60-step verifiable Lua WASM RLOO (`3,840` rollouts), lifting `math_lua_v1` pilot scores from `~8–9%` to `16.11–17.44%`.

---

## 4. Maze Navigation, Counterfactual Twins, Rollouts & Maze RL (`maze_loop_fuel/`)

Full guides: **[maze_loop_fuel/README.md](../../maze_loop_fuel/README.md)** · **[Maze RL Pilot](../../maze_loop_fuel/rl/README.md)** · **[Maze Reuse (7-Way Multi-Task)](../../maze_loop_fuel/reuse/README.md)** · **[Maze Simulator (Browser)](../maze_simulator/index.html)**

Standard maze datasets allow trivial shortcuts (e.g., "always go east" or "take the first open corridor"). `maze_loop_fuel/` systematically closes every shortcut:

- **Counterfactual Maze Twins (`maze_loop_fuel build`):** `6,000` training pairs (`12,000` rows) where two histories share the exact same goal, final coordinates, wall readings, and last `2–4` (or OOD `6–8`) moves—differing only in an earlier side trip so the required next move flips. Every layout is canonicalized across all 8 dihedral symmetries to guarantee **zero overlap** with Tiny MazeEval (`20` boards), Demo A/B (`12` pairs), Fresh (`36` `4×4–6×6` boards), and Arcade v1 (`50` dev/test boards).
- **Full-Episode DFS Rollouts & Hard-Fork Continuation (`maze_loop_fuel/rollout.py`, [v3 audit](../reviews/maze_rollouts_v3.md)):** Mixes complete DFS + wall-recovery trajectories with counterfactual twins to move models from single-step decisions to full unassisted maze solving:
  - `Mantis-Turbo rollout_v1 / v2`: **`34/36` (`94.4%`)** fresh unseen mazes, **`20/20` (`100%`)** Tiny MazeEval, **`299/300`** `val` twins, **`0.0%` wall hits** ([results](../results/mantis_turbo_maze_results.md)).
  - `Mantis-Raptor routes_v3`: **`33/36` (`91.7%`)** fresh unseen mazes, **`19/20`** Tiny MazeEval, **`0/682` wall hits** ([results](../results/mantis_raptor_maze_routes_v3.md)).
- **Targeted Failure Recovery (`maze_loop_fuel/recovery.py`):** Builds `3,000` balanced actions targeting observed failure modes (adjacent goals conflicting with compass order, 3rd-visit exhausted-fork returns, remaining branches, and `6–8` step delays).
- **Online Maze RL (`python -m maze_loop_fuel.rl`):** Gymnasium-style `MazeEnv` supporting three policy modes on identical board schedules using leave-one-out REINFORCE:
  1. `direct` — Next-move compass actions (`N E S W`) at every turn
  2. `guided` — Structured 5-choice policy parameters injected into a host Lua skeleton
  3. `lua` — Unrestricted synthesis of a complete `local function decide(h, gx, gy)` executed in the sandboxed Lua 5.4 WASM VM across every board in the batch
- **7-Way Maze Reuse (`python -m maze_loop_fuel.reuse`):** Turns 600 counterfactual maze pairs into 7 distinct tasks over the exact same histories (Direct, Trace, Execute Lua, Write Lua, Repair Lua, Strategy Selection, and Live Episode Reward).

---

## 5. Hula Arcade: 13 Interactive Games, Browser Replays & RL (`arcade/`)

Full guides: **[arcade/README.md](../../arcade/README.md)** · **[Arcade Benchmark v1](../../arcade/benchmark/README.md)** · **[Arcade RL](../../arcade/rl/README.md)** · **[Six Chance Games](../../arcade/chance/README.md)** · **[Expedition](../../arcade/expedition/README.md)**

**Hula Arcade** is a self-contained, zero-dependency suite of **13 deterministic interactive games** playable offline in a browser, over CLI/JSON pipes, via sandboxed Lua callbacks, or natively by any Hula checkpoint:

| Family | Games | What They Test | Offline Player |
| --- | --- | --- | --- |
| **5 Twin Puzzles** | `crate` (Crate Escape), `rail` (Switchyard), `code` (Codebreaker), `shell` (Shell Shuffle), `forge` (Number Forge) | Lookahead, irreversible mistakes, information-gathering probes, state tracking; each has a warm-up + **Twin A / Twin B** | [`arcade/index.html`](../../arcade/index.html) |
| **6 Games of Chance** | `orchard`, `lantern`, `ferry`, `beacon`, `scout`, `towers` | Exploration vs. exploitation, optimal stopping, deadlines, Bayesian belief updates, value of information, correlated failures (`15,000`-scenario practice catalog + exact rational expected-value solver) | [`arcade/chance/index.html`](../../arcade/chance/index.html) |
| **Expedition** | `expedition` (`3×3` to `7×7` islands) | Multi-step route planning under unknown weather (`sun`/`storm`), hidden rock/supply tiles, forecast fees, and hard deadlines | [`arcade/expedition/index.html`](../../arcade/expedition/index.html) |
| **Maze** | `maze` (`2×2` to `9×9`) | Unified Arcade adapter over `MazeEnv` | [`docs/maze_simulator/index.html`](../maze_simulator/index.html) |

### Unified RL Interface (`ArcadeEnv`)
All 13 games expose one standard-library `reset` / `step` / `observe` / `replay` API (`from arcade.rl import ArcadeEnv`), keeping hidden worlds strictly out of model prompts while supporting:
- **Matched-world group rollouts:** Sample `K` candidate episodes on the exact same layout and hidden random world so variance comes purely from policy choices, not luck.
- **Exact public-information regret:** Validation compares realized policy returns against an exact belief-state optimal solver (`action_values`).
- **Browser replay inspection:** Save any model or Lua rollout as JSON and step through every turn (including exact verbatim `Model input`) offline in the HTML players.

---

## 6. Targeted Diagnostic Curricula (`docs/results/training_curriculum_v1.md`)

To diagnose and fix specific small-model failure modes before scaling, Project Hula maintains isolated, audited micro-curricula documented in **[docs/results/training_curriculum_v1.md](../results/training_curriculum_v1.md)** and **[plans/training_curriculum_v1.md](../../plans/training_curriculum_v1.md)**:

- **Balanced Choice Curriculum (`scripts/choice_curriculum.py`)** — Defeats constant-letter `(A)`/`(B)` bias on multiple-choice ordering and tracking via cyclic ABC permutations and 45-view evaluation.
- **Two Orchards Paired Decisions (`scripts/orchard_curriculum.py`)** — Balanced 2-day exploration/exploitation pairs where a single evidence change flips the optimal opening.
- **Sandboxed Tool Demonstrations (`scripts/tool_curriculum.py`)** — Multi-turn SQLite, Lua, and Bash investigation trajectories executed and replayed in isolated Podman workers with strict reply-only loss masking.

---

## Quick Verification Commands

```bash
# Rust synthesis & shard-packing unit tests
cargo test --offline

# Post-training (SFT, RLOO, contracts, Lua WASM grading)
uv run pytest tests/test_posttrain*.py tests/test_rloo_trainer.py tests/test_sft_trainer.py tests/test_icot_loop_fuel.py

# Maze Loop-Fuel, rollouts, recovery, reuse & Maze RL
uv run pytest maze_loop_fuel tests/test_maze_eval.py tests/test_maze_simulator.py

# Hula Arcade (all 13 games, Benchmark v1, Chance, Expedition & Arcade RL)
uv run pytest arcade

# Quick Arcade Benchmark v1 smoke run (standard library only, no GPU required)
python3 -m arcade.benchmark run --baseline random --split smoke
```
