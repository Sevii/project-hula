# Project Hula

The goal of project hula is to play around with looped transformers.

We want to create heavily looped transformer based LLMs that are fast to train on our hardware.

By fast I mean takes 1-2 hours on my desktop.



# Our Process 

1. Come up with ideas for tiny LLMs
2. Create custom kernels for them 
3. Train them 
4. See how they work 
5. Post on twitter and make jokes
6. Repeat 

## Current Flagship: Mantis-Turbo (`25.65M`)

Read the full technical report: **[Mantis-Turbo Technical Report](docs/mantis_turbo_technical_report.md)** · **[21-Model `math_lua_v1` Scorecard](docs/math_lua_model_comparison.md)** · **[Maze Loop-Fuel & Rollout Results](docs/mantis_turbo_maze_results.md)**.

**Mantis-Turbo** (`25.65M` params, 4-lane mHC + alternating 32-expert Micro-MoE Gear A / signed peer-comparison Gear B, custom Blackwell `sm_120` CUDA kernels, `12 MiB` KV cache at `T=2048`) trains on `1.0B` tokens in **`3.27 hrs`** (`8.26 GiB` VRAM) on a single RTX 5070 Ti and currently holds Project Hula's top marks across reasoning, code, and interactive spatial navigation:

| Benchmark | Result | Checkpoint |
|---|---|---|
| **`math_lua_v1` Pilot Overall** *(21 models, WASM)* | **`16.67%`** (**#1**, `90s` / `189 MiB` VRAM) | `mantis_turbo_1B_v2_maze_rollout_m5_rloo` |
| **GSM8K / BBH Boolean / BBH Logical Deduction** | **`3/100`** (`89%`v) · **`78/100`** · **`34/100`** *(all-time highs)* | `mantis_turbo_1B_v2_maze_rollout_m5_rloo` |
| **MBPP-Lua (`pass@1` / valid / EOS)** | **`1/100`** (`93%` valid / `98%` EOS) | `mantis_turbo_1B_v2_maze_rollout_m5_rloo` |
| **Frozen Tiny MazeEval (`20` unseen boards, unmasked)** | **`20/20` (`100.0%`, `0.0%` wall)** · **`16/16`** recovery · **`12/12`** Demo A/B | `maze_rollout_v2` (`16/20` retained after M5-RLOO) |
| **Fresh Unseen `4×4–6×6` Mazes (`36` episodes)** | **`34/36` (`94.4%`, `0.0%` wall, `0.663` eff > DFS `0.614`)** | `maze_rollout_v1` (`32/36`, `0.692` eff on `v2`) |
| **Counterfactual Maze Twins (`val` / OOD `6–8` delay)** | **`299/300` (`99.7%`)** · **`104/150` (`69.3%`)** (`0%` on suffix-only) | `maze_rollout_v2` / `maze_rollout_v1` |
| **Lua 5.4 Execution (`val_id`) & WASM Plan-to-Code** | **`71.25%`** exact match · **`100.0%` (`200/200`)** WASM `pass@1` | `mantis_turbo_1B_v2_stage2_pathA` |
| **Custom Blackwell (`sm_120`) Gear B CUDA Kernels** | **`11.72×`** `B=1` kernel (`20.0 µs`), **`1.48×`** E2E decode (`136.1 tok/s`), **`0`** memcheck errors | `models/mantis_turbo/kernels/` |







## Tooling

- Use Rust, Python, and C as needed.
- Use `uv` for Python.

## Hardware (`popos` Desktop)

- **OS**: Pop!_OS 22.04 LTS (`x86_64`, kernel `7.2.15-76070215-generic`)
- **GPU**: NVIDIA GeForce RTX 5070 Ti
  - **VRAM**: 16 GB (`16303 MiB` total; ~250 MiB used by desktop session)
  - **Architecture / Compute Capability**: Blackwell (`sm_120` / compute cap `12.0`)
  - **Power Limit**: 300 W
  - **Driver / CUDA**: `595.104.02` / CUDA `13.2`
- **CPU**: AMD Ryzen 9 9950X
  - **Cores / Threads**: 16 cores / 32 threads (up to 5.76 GHz)
  - **Cache**: 16 MiB L2, 64 MiB L3
- **RAM**: 64 GB nominal (`60 GiB` / `63,333,816 kB` usable; ~52–55 GiB typically available) + 16 GB zram swap
- **Storage**: Dual 2 TB NVMe SSDs (Samsung 990 PRO 2TB + Crucial P510 2TB); `/` is 1.8 TB (~488 GB available)

## Training Data (`popos:~/Projects/trainingdata`, `~/Projects/hula_shards` & `data/`)

Full inventory, token counts, shard manifests, tokenizers, and format guide: **[docs/trainingdata.md](docs/trainingdata.md)**.

Storage on `popos` is split cleanly into **permanent raw corpora** (`~/Projects/trainingdata/`, ~58 GB, ~60–65B unique tokens) and **disposable compiled `.bin` shard caches** (`~/Projects/hula_shards/`, ~9.3 GB across unified `shards_8k/` and `shards_16k/` pools with zero symlinks):

```text
~/Projects/
├── trainingdata/              # Permanent raw/source datasets & tokenizers ONLY (no .bin shards or staging scratch)
│   ├── proof-pile-2/          # 48 GB  (~50–55B tok math/science/code)
│   ├── dclm_edu/              # 6.9 GB (~5.0B tok filtered DCLM-Edu)
│   ├── english_prose/         # 2.5 GB (~2.0B tok filtered FineWeb-Edu)
│   ├── OpenFrontier-10K/      # 103 MB (verified frontier reasoning traces)
│   ├── hula_custom/           # 50 MB  (permissive code & docs)
│   ├── lua_corpus/            # 9.8 MB (permissive Lua 5.4 OSS code & docs)
│   ├── shared_synth_v2/       # 172 MB (+ loop30_synth/, probeloop50_synth/, trapdoor24_icot/)
│   ├── loop30_tokenizer/      # 8,192-vocab byte-level BPE
│   └── gecko50_tokenizer/     # 16,384-vocab byte-level BPE
└── hula_shards/               # Disposable compiled .bin caches — ONE unified pool per tokenizer
    ├── shards_8k/             # prose/, code/, science/, synth/, lua_oss/ (stream) + *_2048/ (binpack+roles)
    ├── shards_16k/            # prose/, code/, math_synth/, lua/, prontoqa/ (stream, 16k vocab)
    └── shards_32k/            # Future 32k-vocab pool for 300M–1B models
```

**Proof-Pile-2** (`EleutherAI/proof-pile-2`, ~55B tokens of mathematical and scientific text and code) in `trainingdata/proof-pile-2/`:

| Subset | Approx. Tokens | Disk Size | Train Split | Validation Split | Test Split | Description |
| --- | ---: | ---: | --- | --- | --- | --- |
| `arxiv` | ~29B | 25 GB | 100 shards (24 GB) | 100 shards (127 MB) | 100 shards (129 MB) | ArXiv subset of RedPajama |
| `open-web-math` | ~15B | 17 GB | 63 shards (17 GB) | 1 file (84 MB) | 1 file (85 MB) | High-quality mathematical web text (OpenWebMath) |
| `algebraic-stack` | ~11B | 7.2 GB | 79 shards (7.1 GB) | 19 shards (39 MB) | 19 shards (39 MB) | Mathematical code across 17 languages (Python, Isabelle, C++, Fortran, TeX, Julia, Lean, Coq, etc.) |

- **File format**: Zstandard-compressed JSON Lines (`.jsonl.zst`), each row containing `{"text": ..., "meta": ...}`.
- **Included assets**:
  - `tokenizer.model` — SentencePiece Llama tokenizer (`492 KB`).
  - `proof-pile-2.py` — Hugging Face `datasets` loading script.
  - `test_dataloader.py` — Example script for loading and tokenizing the dataset.

## General assistant instruction following

The [Smol-SmolTalk expansion](docs/smol_sft.md) adds 20,000 automatically screened assistant conversations alongside reviewed v9. It covers the local dataset inventory, the offline rebuild and the optional `--extra-bundle` flag for a 22,000-conversation run.

The [SFT expansion report](docs/sft_expansion.md) describes how the 1,000 Lua and 1,000 assistant candidates were generated. Run [offline batch validation](docs/sft_validation.md) to group issues before reviewing individual examples. [Reviewed exports v7](docs/sft_validation.md#reviewed-exports-v7) preserve the v6 training messages and address all 80 remaining Lua grading findings.

The [assistant SFT plan](ASSISTANT_SFT_PLAN.md) covers the [100 reviewed conversations](data/assistant_sft/reviewed_v1/train.jsonl), local reproduction and expansion to 1,000 and 20,000 examples.

## Lua instruction following

The [Ling-Coder Lua improvement plan](LING_CODER_LUA_PLAN.md) starts with 100 source rows for independent agent review. It covers compact SFT answers, verifiable RL tasks, temporary file access and a budget of up to 20 human spot checks.

The [Lua SFT plan](LUA_SFT_PLAN.md) covers 100, 1,000 and 20,000 training conversations. [Generate or verify the pilot](docs/lua_sft_generation.md) using the [100 authoring briefs](docs/lua_sft_pilot.md).

## Benchmarks (`hula-bench`)

All Hula evaluations—including the bundled original Quick/Mid suite (`core`), `math-lua`, `instructions`, `maze`, and the new Superintelligence-1 comparison suite (`lm-eval`, `math500`, `hf-baseline`, `compare`)—are unified under **`uv run hula-bench`** (see **[docs/benchmarks.md](docs/benchmarks.md)**).

[Run Quick and Mid](docs/evaluation.md) (`hula-bench core`) with a frozen set of examples. Both suites use standard greedy generation for answer accuracy. See the [evaluation plan](EVALUATION_PLAN.md) for task counts and controls.

[Tiny MazeEval](docs/maze_eval.md) (`hula-bench maze`) tests navigation and recovery from wrong turns on 20 short, interactive mazes. It runs independently of Quick and Mid.

## Models & training plans

The [Hula training curriculum v1 proposal](plans/training_curriculum_v1.md) separates pre-training, supervised demonstrations and live sandbox post-training. The [stage and suite catalog](plans/training_curriculum_v1.yaml) lists checkpoint parents and pilot budgets.

- **Mantis-50M** will compare [Prime](docs/model_concepts/mantis_prime_concept.md), [Raptor](docs/model_concepts/mantis_raptor_concept.md) and [Hive](docs/model_concepts/mantis_hive_concept.md) on a shared 100M pilot and 2B pretraining recipe. [Prime pretraining guide](models/mantis_prime/README.md) · [Raptor pretraining guide](models/mantis_raptor/README.md) · [Hive pretraining guide](models/mantis_hive/README.md) · [Build plan and data review](MANTIS50_TRAINING_PLAN.md) · [Data configuration](models/mantis50/data.py) · [2B CPU replay](docs/audits/mantis50_full_v1.json)
- **Kestrel-Mantis (26.03M, design concept)** combines Kestrel’s once-per-token FiLM specialists with Mantis’s four-lane comparison. [Design and pilot plan](docs/model_concepts/kestrel_mantis_concept.md) · [CPU reference](scripts/check_kestrel_mantis.py)
- **Mantis-Turbo (`mantis_turbo`, `25.65M` Two-Gear alternating Micro-MoE + signed 4-lane comparison):** [Technical Report](docs/mantis_turbo_technical_report.md) · [Maze Results](docs/mantis_turbo_maze_results.md) · [21-Model Scorecard](docs/math_lua_model_comparison.md) · [Package](models/mantis_turbo/)
- **Trapdoor-24M (`trapdoor24`, `24.8M` Burrow Micro-MoE + 4-lane mHC + Causal KV Latch):** [Exp 6A Results](docs/loop_fuel_release_v1_exp6a_results.md) · [M5 & Exp 6B Results](docs/m5_and_exp6b_results.md) · [Slot Ablation](docs/trapdoor24_slot_ablation_results.md) · [Package](models/trapdoor24/)
- **Shrew-16M (`shrew16`, RouteLoop-16M `16.6M` tiny heavily-looped micro-MoE):** [README](models/shrew16/README.md) · [Spec](docs/model_concepts/routeloop16_concept.md) · [Results](docs/model_concepts/shrew16_results.md)
- **Gecko-50M (`gecko50`, Loop-50 `49.2M`, Lua + PrOntoQA mix):** [README](models/gecko50/README.md) · [Plan](LOOP50_TRAINING_PLAN.md) · [Results](docs/gecko50_results.md)
- **ProbeLoop-50M (`50.1M`):** [README](models/probeloop50/README.md) · [Plan](PROBELOOP50_TRAINING_PLAN.md) · [Results](docs/probeloop50_results.md)
- **Loop30 (`29.4M`):** [README](models/loop30/README.md) · [Plan](LOOP30_TRAINING_PLAN.md) · [Results](docs/model_concepts/loop30_results.md)

## Post-training (CPT, SFT, RFT, RLOO, DPO)

See [SFT and Lua RL v2](docs/posttrain_v2.md) for current grading rules, training defaults, checkpoint compatibility and local checks.

The [Shrew16 SFT and evaluation plan](SHREW16_SFT_EVAL_PLAN.md) lays out the next implementation steps for the 2,000-example v9 pilot. The [readiness assessment](docs/shrew16_v9_readiness.md) records the local checks and remaining blockers.

The [General PyTorch Post-Training Plan](POST_TRAINING_PLAN.md) proposes a shared native PyTorch stack for the Hula models. Task specs live in [LUA_SFT_PLAN.md](LUA_SFT_PLAN.md), [ASSISTANT_SFT_PLAN.md](ASSISTANT_SFT_PLAN.md), [PRONTOQA_SFT_PLAN.md](PRONTOQA_SFT_PLAN.md), and [RL_PLAN.md](RL_PLAN.md).

## Chain-of-thought reasoning

The [PrOntoQA training plan](PRONTOQA_SFT_PLAN.md) compares proof writing with direct answers on one-pass and two-pass Loop30, followed by ProbeLoop-50M. Train on one to three hops and test whether the model follows a changed rule on four- and five-hop problems.

The [Latent50 data generation plan](PRONTOQA_100K_DATA_PLAN.md) specifies 50,000 PrOntoQA pairs (100,000 training prompts), proof verification and separate tests for longer chains. [Reproduce the first 100 prompts and read the review](docs/prontoqa_smoke_review.md).

## Reinforcement learning

The [Loop30 RL pilot plan](RL_PLAN.md) starts with 256 sampled answers to simple addition problems. If the model produces enough correct and incorrect answers for the same prompts, compare RL with supervised fine-tuning. A separate one-line Python task comes next if the result holds up.

## Custom CUDA & Triton kernels

Follow the [Custom Kernel Authoring Guide](docs/kernel_authoring.md) (Blackwell `sm_120` / CUDA 13.2 rules, `torch.library.custom_op` pattern, 5-stage gatekeeper, and roofline profiling playbook) and the [LLM Kernel Prompt Kit](docs/kernel_prompts.md) (ready-to-run mission prompts for DeepSeek 4.1 Flash and other coding models targeting `pass2_attn`, `pass2_decode`, `resid_add_rmsnorm_gate`, and shared ops). See [`models/loop30/kernels/custom/rmsnorm_gate/`](models/loop30/kernels/custom/rmsnorm_gate/) for the verified reference CUDA kernel (`2.39×` faster GPU time than `torch.compile`, `884 GB/s` = `98.6%` peak GDDR7 bandwidth, `0` sanitizer errors).

## Live Training Dashboard, Job Queue (`hula-q`), & Model X-Ray

Overnight and remote desktop jobs on `popos` are queued via **`hula-q`** (`pueue` + snapshot isolation + `gpu`/`cpu` lanes; full guide & agent runbook in **[docs/queue.md](docs/queue.md)**):

```bash
# One-time popos setup (pueued + hula-dashboard systemd user services)
ssh popos 'bash -s' < scripts/setup_popos_queue.sh

# Check popos health and queue a YAML batch from Mac
uv run hula-q doctor
uv run hula-q submit queues/examples/smoke_test.yaml --dry-run
uv run hula-q submit queues/examples/smoke_test.yaml
```

Training runs write flushed JSONL telemetry (`metrics.jsonl`, `evals.jsonl`, `config.json`) under `runs/<run_name>/` on `popos`. The modular self-hosted dashboard (`shared.dashboard`, zero external dependencies) integrates **Runs & Charts**, live **Queue** control + log viewer, live RTX 5070 Ti host telemetry, and the **Model X-Ray** tab (`/xray`, see [INSPECTION_PLAN.md](INSPECTION_PLAN.md)).

The [Research dashboard](docs/research.md) at `/research` explores saved neuron activations and sparse autoencoder features. It includes a model catalog, searchable examples, token heatmaps, distributions and feature comparisons. See the [design plan](plans/research_dashboard_and_feature_discovery_plan.md) for the original scope.

### Start on `popos`
```bash
ssh popos 'cd ~/Projects/hula && nohup ~/.local/bin/uv run python -m hula.dashboard --runs-dir runs --host 127.0.0.1 --port 8787 > runs/dashboard.log 2>&1 &'
```

### View from Mac
Open an SSH port forward from your Mac and visit **http://localhost:8787**:
```bash
ssh -N -L 8787:127.0.0.1:8787 popos
```

### Quick Training Commands (on `popos`)
```bash
# Sync code from Mac -> popos
./scripts/sync_to_popos.sh

# 100M-token pilot (~11 min GPU time: Stage 1 -> Stage 2A -> Stage 2B)
uv run python -m hula.train --stage stage1 --pilot-scale 0.1 --log-every 10 --val-every 100
uv run python -m hula.train --stage stage2a --pilot-scale 0.1 --init-from runs/pilot_stage1_100M/ckpt_final.pt --log-every 5 --val-every 30 --diag-every 30
uv run python -m hula.train --stage stage2b --pilot-scale 0.1 --init-from runs/pilot_stage1_100M/ckpt_final.pt --log-every 5 --val-every 45

# Full Loop30 spec run (~1.9 hr GPU time: 1B base -> 200M 2-pass + 295.4M FLOP-matched control)
uv run python -m models.loop30.train --stage stage1
uv run python -m models.loop30.train --stage stage2a --init-from runs/loop30/stage1_base/ckpt_final.pt
uv run python -m models.loop30.train --stage stage2b --init-from runs/loop30/stage1_base/ckpt_final.pt

# ProbeLoop-50M 10% pilot (strict IEEE FP32 paired core; wait until Loop30 finishes on popos!)
uv run python -m models.probeloop50.train --stage warmstart --pilot-scale 0.1
uv run python -m models.probeloop50.train --stage probe --pilot-scale 0.1 --init-from runs/probeloop50/pilot_warmstart_100M/ckpt_final.pt
uv run python -m models.probeloop50.train --stage ctrl_recurrence --pilot-scale 0.1 --init-from runs/probeloop50/pilot_warmstart_100M/ckpt_final.pt

# Shrew-16M (tiny heavily-looped micro-MoE: bench gate + 10% pilot + full 1B)
uv run python -m models.shrew16.bench
uv run python -m models.shrew16.train --stage shrew16 --pilot-scale 0.1
uv run python -m models.shrew16.train --stage shrew16

# Mantis-Turbo (flagship 25.65M Two-Gear looped Micro-MoE via hula-q on popos)
uv run hula-q submit queues/mantis_turbo_1b_v2.yaml
uv run hula-q submit queues/mantis_turbo_maze_pilot.yaml
uv run hula-q submit queues/mantis_turbo_maze_rollout.yaml
uv run hula-q submit queues/mantis_turbo_maze_m5_and_v2.yaml
```


### Custom Code & Docs Corpus (`hula_custom/`)

Built from local projects and verified permissive open-source repositories (`~51.4 MB` compressed, Proof-Pile-2 `.jsonl.zst` format, secret-scrubbed and cross-split decontaminated):

| Track | Directory / Shards | Files | Packed Docs | Uncompressed | Compressed | Est. Tokens | Purpose |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Track A (Holdout)** | `holdout_native/holdout_000.jsonl.zst` | 1,057 | 134 | 2.22 MB | 0.47 MB | ~0.58M | Pre-2025 native Sledge-written code (zero-contamination eval/perplexity/FIM holdout — **never train on**) |
| **Track B (Code)** | `code_corpus/sledge_2025plus_000.jsonl.zst`<br>`code_corpus/oss_permissive_000..003.jsonl.zst` | 30,086 | 9,402 | 206.65 MB | 40.46 MB | ~54.17M | 2025+ Sledge source code (~6.87M tok) + permissive OSS code (~47.31M tok; `pico-sdk` capped; balanced across Go, Java, Scala, Python, TS, Rust, C/C++, JS, LaTeX, etc.) |
| **Track C (Docs)** | `docs_corpus/sledge_docs_000.jsonl.zst`<br>`docs_corpus/oss_docs_000.jsonl.zst` | 5,138 | 5,138 | 28.83 MB | 8.07 MB | ~7.56M | Separate Markdown/reST/design-doc dataset from 2025+ Sledge & permissive OSS (excludes Track A docs and fiction) |

- **Metadata & audit**: `MANIFEST.json` (repo/language counts, licenses, shard SHA-256s) and `audit_report.md` in `hula_custom/`.
- **Rebuilding & syncing**: Configured in `data_build/manifest.json` and built via `python3 data_build/build_corpus.py`, then synced with `rsync -avh data_build/out/ popos:~/Projects/trainingdata/hula_custom/`. See `TRAINING_DATA_PLAN.md` for details.

### Permissive Lua Corpus (`lua_corpus/`)

Built from 28 verified MIT / Apache-2.0 Lua repositories in `/Users/nicholassledgianowski/Projects/Reference_Repositories/lua` (`~9.7 MB` compressed, Proof-Pile-2 `.jsonl.zst` format, secret-scrubbed, deduplicated, and Track A holdout-decontaminated):

| Track / Group | Directory / Shards | Repos | Files | Packed Docs | Uncompressed | Compressed | Est. Tokens | Purpose |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Core OSS Lua Code** | `code_corpus/lua_oss_000.jsonl.zst` | 27 | 5,646 | 1,445 | 31.97 MB | 6.25 MB | ~8.38M | Balanced MIT/Apache-2.0 Lua code (`kong`, `xmake`, `lua-language-server`, `apisix`, `hammerspoon`, `luarocks`, `Penlight`, `lite-xl`, `lua-http`, `skynet`, `tokyonight.nvim`, `luvit`, `busted`, `nvim-treesitter`, etc.) |
| **Embedded IoT Lua Code** | `code_corpus/luatos_iot_000.jsonl.zst` | 1 | 1,203 | 428 | 11.31 MB | 2.01 MB | ~2.96M | Deduplicated & capped `LuatOS` (MIT) embedded Lua kept in a separate shard for easy inclusion/exclusion |
| **English Lua Docs** | `docs_corpus/lua_docs_000.jsonl.zst` | 26 | 742 | 742 | 5.51 MB | 1.43 MB | ~1.44M | Separate English Markdown/reST docs from the core Lua repos (Chinese docs/locales excluded) |

- **Metadata & audit**: `MANIFEST.json` and `audit_report.md` in `popos:~/Projects/trainingdata/lua_corpus/`.
- **Rebuilding & syncing**: Configured in `data_build/lua_manifest.json` and built via `python3 data_build/build_lua_corpus.py`, then synced with `rsync -avh --delete data_build/out_lua/ popos:~/Projects/trainingdata/lua_corpus/`.

## Sub agents 

You are authorized to use Deepseek 4.1 Flash subagents via opencode using our OPENCODE_API_KEY
It is in secrets.env

# Structure

- `shared/` — model-agnostic building blocks (`blocks.py`), uint16 multi-domain dataloader (`data.py`), kernel registry (`kernels/`), optimizer/checkpointing (`optim.py`), post-training SFT/RLOO (`posttrain/`), job queue (`queue/`), frozen evaluation suite (`evaluation/`), and multi-model dashboard (`dashboard.py`).
- `models/<model_name>/` — self-contained tiny model packages (`mantis_turbo/`, `trapdoor24/`, `shrew16/`, `gecko50/`, `probeloop50/`, `loop30/`), each with its own `config.py`, `model.py`, `kernels/`, `train.py`, `eval.py`, `bench.py`, and `tests/`.
- `maze_loop_fuel/` — isolated counterfactual maze twin corpus builder, leakage-free full-episode DFS & hard-fork rollout generator (`rollout.py`), evaluator with Gear B causal probes, and unit tests.
- `queues/` — declarative YAML `hula-q` (`pueue`) job graphs for reproducible remote runs on `popos`.
- `hula/` — thin backward-compatibility shims re-exporting `shared/` and `models/loop30/` so legacy commands keep working.



# The Desktop 
Use `ssh popos`



# Verification 

Reasoning Gym 
/Users/nicholassledgianowski/Projects/llms/reasoning-gym





