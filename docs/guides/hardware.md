# Reference Hardware, Storage & Training Infrastructure

Project Hula is built around a simple constraint: **every model should train from scratch to 1B tokens in roughly 1.5 to 3.5 hours on a single consumer desktop GPU** so architectural hypotheses, custom CUDA kernels, and post-training curricula can be iterated quickly without a cluster.

This document records the reference workstation used for all local timing, VRAM, and throughput numbers in the repository, along with our storage layout, remote job queue, and cloud overflow setup.

---

## Primary Reference Workstation

All local pretraining, post-training, kernel profiling, and evaluation timings were measured on a single Linux desktop workstation:

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 5070 Ti (`16 GB` GDDR7 / `16,303 MiB` total; ~`250 MiB` desktop overhead) |
| **GPU Architecture** | NVIDIA Blackwell (`sm_120`, compute capability `12.0`), `300 W` TDP |
| **Driver / CUDA** | NVIDIA `595.104.02` / CUDA `13.2` (`pytorch-cu130`) |
| **CPU** | AMD Ryzen 9 9950X (`16` cores / `32` threads, up to `5.76 GHz`, `16 MiB` L2, `64 MiB` L3) |
| **System RAM** | `64 GB` (`60 GiB` usable) + `16 GB` zram swap |
| **Storage** | Dual `2 TB` NVMe SSDs (Samsung 990 PRO `2 TB` + Crucial P510 `2 TB`) |
| **OS** | Pop!_OS 22.04 LTS (`x86_64`, Linux `7.2.15`) |

### Why This Envelope Shapes the Architectures

- **16 GB VRAM budget:** Models stay in the `16M–50M` parameter range (`32–100 MiB` BF16 weights) so full backpropagation through time (BPTT) across `6–20` recurrent loops fits comfortably with microbatch sizes of `2–8` at `T = 2,048`—often without activation checkpointing.
- **L2-resident shared cores:** Heavily looped micro-MoE cores (`20–26 MiB` in BF16) stay hot inside GPU cache during batch-1 autoregressive decoding, enabling `120–190+ tok/s` single-stream decode on custom Blackwell `sm_120` CUDA kernels.
- **Pre-run VRAM & throughput gates:** Every model package ships a `bench.py` gate that executes 20 worst-case updates and verifies VRAM headroom (`<= 12 GiB` allocated or configured safety margin) before launching a multi-hour run.

### Cloud Overflow (Optional)

For parallel 50M-parameter comparisons (`Mantis-Hive` and `Mantis-Raptor` 1B pretraining), we also support single-GPU cloud runs via [Modal](https://modal.com) (NVIDIA H100 / L40S). See **[docs/guides/modal_hive.md](modal_hive.md)** and [`scripts/modal_raptor.py`](../../scripts/modal_raptor.py) for launch and volume recovery instructions. All cross-model benchmark evaluations and latency numbers are still re-measured on the local RTX 5070 Ti for apples-to-apples comparisons.

---

## Training Data & Storage Layout

For full dataset inventories, token counts, shard manifests, tokenizers, and packing formats, see **[docs/guides/trainingdata.md](trainingdata.md)**.

Local storage separates **permanent raw source corpora** (`trainingdata/`, ~`58 GB`, ~`60–65B` unique tokens) from **disposable compiled `uint16` `.bin` shard caches** (`hula_shards/`, ~`9.3 GB` across unified per-tokenizer pools):

```text
<DATA_ROOT>/
├── trainingdata/              # Permanent raw/source datasets & tokenizers
│   ├── proof-pile-2/          # 48 GB  (~50–55B tok: ArXiv, OpenWebMath, Algebraic-Stack)
│   ├── dclm_edu/              # 6.9 GB (~5.0B tok filtered DCLM-Edu)
│   ├── english_prose/         # 2.5 GB (~2.0B tok filtered FineWeb-Edu)
│   ├── OpenFrontier-10K/      # 103 MB (verified frontier reasoning traces)
│   ├── hula_custom/           # 50 MB  (permissive multi-language code & docs)
│   ├── lua_corpus/            # 9.8 MB (permissive MIT/Apache-2.0 Lua 5.4 code & docs)
│   ├── shared_synth_v2/       # 172 MB (+ loop30_synth/, probeloop50_synth/, trapdoor24_icot/)
│   ├── loop30_tokenizer/      # 8,192-vocab byte-level BPE (single-digit isolated)
│   └── gecko50_tokenizer/     # 16,384-vocab byte-level BPE
└── hula_shards/               # Disposable compiled .bin caches (one pool per tokenizer)
    ├── shards_8k/             # prose/, code/, science/, synth/, lua_oss/ + *_2048/
    ├── shards_8k_kestrel_v3/  # Pinned v3 deduplicated pools (Kestrel-25M v3 & Mantis-50M)
    ├── shards_16k/            # prose/, code/, math_synth/, lua/, prontoqa/
    └── shards_32k/            # Reserved 32k-vocab pool for larger follow-up models
```

### Primary Source Corpora

**Proof-Pile-2** (`EleutherAI/proof-pile-2`, `.jsonl.zst` format, ~`55B` tokens):

| Subset | Approx. Tokens | Disk Size | Description |
| --- | ---: | ---: | --- |
| `arxiv` | ~29B | 25 GB | ArXiv scientific papers (RedPajama subset) |
| `open-web-math` | ~15B | 17 GB | Mathematical web text (OpenWebMath) |
| `algebraic-stack` | ~11B | 7.2 GB | Mathematical & formal code across 17 languages (Python, Lean, Coq, C++, Julia, etc.) |

**Custom Permissive Code & Docs (`hula_custom/`)** (~`51.4 MB` compressed, secret-scrubbed and cross-split decontaminated; built via `data_build/build_corpus.py`, see [TRAINING_DATA_PLAN.md](../../TRAINING_DATA_PLAN.md)):

| Track | Files | Packed Docs | Compressed | Est. Tokens | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| **Track A (Holdout)** | 1,057 | 134 | 0.47 MB | ~0.58M | Zero-contamination native code holdout (eval only — never train on) |
| **Track B (Code)** | 30,086 | 9,402 | 40.46 MB | ~54.17M | Permissive OSS code balanced across Go, Java, Scala, Python, TS, Rust, C/C++, JS, LaTeX |
| **Track C (Docs)** | 5,138 | 5,138 | 8.07 MB | ~7.56M | Separate Markdown/reST technical documentation |

**Permissive Lua Corpus (`lua_corpus/`)** (~`9.7 MB` compressed from 28 MIT/Apache-2.0 Lua repositories; built via `data_build/build_lua_corpus.py`):

| Track / Group | Repos | Files | Compressed | Est. Tokens | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| **Core OSS Lua Code** | 27 | 5,646 | 6.25 MB | ~8.38M | Balanced MIT/Apache-2.0 Lua (`kong`, `xmake`, `lua-language-server`, `apisix`, `luarocks`, `Penlight`, `busted`, etc.) |
| **Embedded IoT Lua Code** | 1 | 1,203 | 2.01 MB | ~2.96M | Deduplicated & capped `LuatOS` (MIT) kept in a separate shard for easy inclusion/exclusion |
| **English Lua Docs** | 26 | 742 | 1.43 MB | ~1.44M | Separate English Markdown/reST docs from the core Lua repos |

---

## Remote Job Queue (`hula-q`) & Live Dashboard

When driving a dedicated Linux GPU workstation from a laptop, Project Hula provides **`hula-q`** — a `pueue`-backed snapshot-isolated job queue with separate `gpu` and `cpu` lanes and declarative YAML manifests under [`queues/`](../../queues). See **[docs/guides/queue.md](queue.md)** for the full setup and operational runbook.

```bash
# Check workstation health, GPU status, and queue daemon
uv run hula-q doctor

# Preview and submit a declarative YAML job graph
uv run hula-q submit queues/examples/smoke_test.yaml --dry-run
uv run hula-q submit queues/examples/smoke_test.yaml
```

### Live Training Dashboard & Model X-Ray

Training runs stream flushed JSONL telemetry (`metrics.jsonl`, `evals.jsonl`, `config.json`) under `runs/<run_name>/`. The zero-dependency self-hosted web dashboard (`shared.dashboard`) exposes:

- **Runs & Charts (`/`)** — Live loss curves, throughput, router entropy, and GPU telemetry
- **Queue (`/queue`)** — Job status and streaming log viewer
- **Model X-Ray (`/xray`)** — Dead-neuron audits, Taylor pruning curves, attention head knockouts, core Jacobian spectra, and SVD diagnostics (see [INSPECTION_PLAN.md](../../INSPECTION_PLAN.md))
- **Research (`/research`)** — Saved neuron activations, token heatmaps, and sparse autoencoder features (see [docs/guides/research.md](research.md))

```bash
# Start the dashboard on the GPU workstation
uv run python -m hula.dashboard --runs-dir runs --host 127.0.0.1 --port 8787

# Forward to a local browser over SSH (if running remotely)
ssh -N -L 8787:127.0.0.1:8787 <gpu-host>
# Then open http://localhost:8787
```

---

## Custom CUDA & Triton Kernels

Project Hula targets Blackwell `sm_120` (CUDA 13.2) with `torch.library.custom_op` kernels verified by a 5-stage gatekeeper (numerical parity, autograd check, `torch.compile(fullgraph=True)`, `compute-sanitizer --tool memcheck`, and roofline profiling).

- Authoring rules & profiling guide: **[docs/guides/kernel_authoring.md](kernel_authoring.md)**
- Reference verified kernels:
  - [`models/loop30/kernels/custom/rmsnorm_gate/`](../../models/loop30/kernels/custom/rmsnorm_gate) (`2.39×` faster than `torch.compile`, `884 GB/s` = `98.6%` peak GDDR7 bandwidth)
  - [`models/shrew16/kernels/custom/`](../../models/shrew16/kernels/custom) (`20.36×` isolated / `1.40×` E2E decode speedup)
  - [`models/trapdoor24/kernels/custom/`](../../models/trapdoor24/kernels/custom) (Sinkhorn `mHC` + micro-MoE decode)
  - [`models/mantis_turbo/kernels/custom/compare_lanes/`](../../models/mantis_turbo/kernels/custom/compare_lanes) (`11.72×` isolated / `1.48×` E2E `B=1` decode speedup)
  - [`models/kestrel25/kernels/custom/film_swiglu/`](../../models/kestrel25/kernels/custom/film_swiglu) (`3.0×` fused FiLM-SwiGLU speedup)
