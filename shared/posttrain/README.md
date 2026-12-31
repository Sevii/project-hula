# Shared Post-Training Stack (`shared/posttrain/`)

`shared.posttrain` is Project Hula's native PyTorch post-training engine for **Supervised Fine-Tuning (`sft`)** and **Verifiable Leave-One-Out Reinforcement Learning (`rloo`)**. It loads any registered Hula architecture (`loop30`, `probeloop50`, `gecko50`, `shrew16`, `trapdoor24`, `mantis_turbo`, `kestrel25`, `mantis_prime`, `mantis_hive`, `mantis_raptor`) through `models.load_model_from_ckpt` and enforces strict tokenizer, manifest, and split-isolation contracts.

Full grading rules, token budgets, and resume contracts: **[docs/guides/posttrain_v2.md](../../docs/guides/posttrain_v2.md)** · **[docs/guides/custom_training.md](../../docs/guides/custom_training.md)**.

---

## Subcommands

### 1. Supervised Fine-Tuning (`python -m shared.posttrain sft`)

Trains on reviewed Lua and general-assistant conversation bundles (with optional `--extra-bundle NAME DIR` additions such as [Smol-SmolTalk](../../docs/reviews/smol_sft.md)):

- **Safety gates:** `--dry-run` audits bundle manifests, vocab/tokenizer hashes, and token counts before allocating GPU time; `--diagnostic-16` runs a fixed 16-row overfit check and discards weights.
- **Memory & router hygiene:** Supports chunked cross-entropy (`--ce-chunk-tokens`), BF16 autocast, custom Blackwell kernels (`--kernels custom`), and periodic MoE expert utilization probes (`--expert-probe-every`).
- **Exact deterministic resume:** `--resume <ckpt>` verifies manifests, ordered IDs, shuffle order, cursor position, optimizer groups, and precision before continuing.

```bash
# Audit data and print planned SFT run summary
uv run python -m shared.posttrain sft \
  --ckpt <path/to/parent_ckpt.pt> \
  --tokenizer <path/to/tokenizer.json> \
  --data-root data/sft_reviewed_v9 \
  --run-dir runs/sft_trial --dry-run

# Run 1-epoch SFT
uv run python -m shared.posttrain sft \
  --ckpt <path/to/parent_ckpt.pt> \
  --tokenizer <path/to/tokenizer.json> \
  --data-root data/sft_reviewed_v9 \
  --run-dir runs/sft_v2 --epochs 1 --peak-lr 1e-5 --kernels custom
```

### 2. Verifiable RLOO (`python -m shared.posttrain rloo`)

Runs REINFORCE with a leave-one-out group baseline (`--group-size 8`, `--prompts-per-step 8`) against deterministic verifiers—requiring **Node.js** and the pinned WebAssembly Lua 5.4 binary (`data/lua_sft/lua.wasm`) with **zero Docker dependency**:

| `--task` | Verifier | What Is Rewarded |
| --- | --- | --- |
| `lua_exec` | `lua-exec-strict-v2` | Exact single-line program output followed by EOS within 12 tokens (rejects held-out `D4` splits). |
| `lua_sft` | `instructions-v2` | Fresh-state Lua 5.4 WASM unit tests (`implement`, `fix`, `edit`, `predict`, `test` — test-writing must pass correct code and kill every supplied mutant). |
| `lua_code` | Lua 5.4 WASM unit tests | Plain-completion Lua 5.4 function synthesis graded against per-problem assertion suites. |

- **Built-in reward-spread probe:** Always run `--probe-only` first to check `mixed_pass_groups` (zero-variance batches skip AdamW; runs with zero optimizer updates exit with code `2`).
- **KL regularization & parity:** Supports reference-model KL penalties (`--kl-coeff 0.02`), exact next-token KL tracking (`probe_first_token_kl`), and optional shaping (`--format-reward`, `--syntax-reward`).

```bash
# 1. Probe reward spread before training (64 prompts x 8 rollouts)
uv run python -m shared.posttrain rloo --task lua_sft \
  --ckpt <path/to/parent_ckpt.pt> \
  --tokenizer <path/to/tokenizer.json> \
  --data-path data/sft_reviewed_v9 \
  --run-dir runs/rloo_probe --probe-only --probe-prompts 64 --group-size 8

# 2. Run verifiable RLOO training
uv run python -m shared.posttrain rloo --task lua_sft \
  --ckpt <path/to/parent_ckpt.pt> \
  --tokenizer <path/to/tokenizer.json> \
  --data-path data/sft_reviewed_v9 \
  --run-dir runs/rloo_run --steps 60 --kl-coeff 0.02 --kernels custom
```

---

## Companion Post-Training Pipelines

The [Osprey-50M chain-of-thought post-training plan](../../plans/osprey50_cot_posttraining.md) proposes a shared reasoning trainer, verified work and a comparison of continued SFT, RLOO and GRPO. The current RL CLI supports the three Lua tasks above.

Alongside `shared/posttrain/`, Project Hula uses two specialized post-training runners for looped silent reasoning:
- **Loop-Fuel iCoT (`models/trapdoor24/icot.py`, `scripts/run_loop_fuel_release.py`):** 10-family progressive trace-dropping trainer shared by Trapdoor-24M, Mantis-Turbo, Kestrel-25M, and the Mantis-50M family.
- **M5 Plain-Prompt Alignment & Lua RLOO (`scripts/run_m5_alignment_sft.py`, `scripts/run_m5_rloo_lua.py`):** Bridges Loop-Fuel checkpoints to plain-prompt GSM8K, BBH, and MBPP-Lua benchmarks.

---

## Files in This Directory

- `cli.py` / `__main__.py` — Command-line entrypoint (`python -m shared.posttrain {sft,rloo}`)
- `sft.py` — Native PyTorch SFT trainer, chunked CE, 16-row diagnostic, and deterministic resume
- `rloo.py` — Verifiable RLOO trainer with parallel WASM grading, KL control, and replay checks
- `contracts.py` — Tokenizer, manifest, bundle, and split-isolation verification
- `datasets.py` / `format.py` / `prontoqa_io.py` — Reviewed SFT/RLOO dataset loaders and prompt renderers
- `verifiers/` — Deterministic task verifiers (`prontoqa.py`; Lua WASM execution lives in `shared/evaluation/instructions.py`)

## Tests

```bash
uv run pytest tests/test_posttrain*.py tests/test_rloo_trainer.py tests/test_sft_trainer.py tests/test_sft_contract_checks.py
```
