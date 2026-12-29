# Project Hula Benchmarks (`hula-bench`)

All Project Hula evaluations—both the original Hula suites (now bundled under `hula-bench core`, `math-lua`, `instructions`, `maze`) and the new Superintelligence-1 comparison benchmarks (`lm-eval`, `math500`, `hf-baseline`, `compare`)—live under one unified CLI: `uv run hula-bench`.

```bash
# List every bundled benchmark suite
uv run hula-bench list
```

---

## Bundled Benchmark Catalog

| Suite | Subcommand | What It Measures |
|---|---|---|
| [Context trial](../../plans/context_trial.md) | `hula-bench context` | 1,000 development episodes covering live conversation, reading and interactive Lua, Bash and SQLite investigations |
| **Core (Legacy Quick / Mid)** | `hula-bench core` | Retention & loop diagnostics: synth ID/OOD, 2D pointer grid, paired edits, bAbI, Reasoning Gym, LAMBADA, BLiMP, HellaSwag-256, Python `pass@1`, private code ([details](evaluation.md)) |
| **Math + Logic + Lua** | `hula-bench math-lua` | Frozen `math_lua_v1`: GSM8K (1,319, now with optional `--samples 8` `maj@4`/`maj@8`/`pass@8`), BBH (750 + 3-shot), MBPP-Lua (397), HumanEval-Lua (161), diagnostics (96) ([details](math_lua.md)) |
| **MATH-500** | `hula-bench math500` | Frozen `HuggingFaceH4/MATH-500` (500 test items, levels 1–5) with balanced `\boxed{}` / canonical / SymPy grading and `pass@1`, `maj@4`, `maj@8`, `pass@8` |
| **Zero-Shot `lm-eval` Parity** | `hula-bench lm-eval` | Exact 0-shot `lm-evaluation-harness` adapter (`arc_easy`, `arc_challenge`, `hellaswag`, `piqa`, `winogrande`, `sciq`, both `acc` and `acc_norm`) with `--depth` support |
| **Instructions** | `hula-bench instructions` | Lua & general assistant instruction-following benchmark panels |
| **Tiny MazeEval** | `hula-bench maze` | Interactive 20-maze sequential decision & recovery benchmark ([details](maze_eval.md)) |
| **HF Baseline Runner** | `hula-bench hf-baseline` | Runs `plasmova/Superintelligence-1` (or any HF CausalLM) on Hula's `math-lua` and `prontoqa` suites using Hula's exact graders |
| **Unified Comparison** | `hula-bench compare` | Generates a Markdown + JSON scoreboard comparing Hula checkpoints vs. `Superintelligence-1 v1.1.0` (`data/eval/baselines/superintelligence_1_v1.1.0.json`) |

---

## Quick Usage Examples

### 1. Prepare frozen `MATH-500` bundle once
```bash
uv run --with datasets hula-bench math500 prepare
```

### 2. Run Superintelligence-1 parity benchmarks on a Hula checkpoint (`popos`)
```bash
CKPT=runs/trapdoor24/trapdoor24_1B/ckpt_final.pt
TOK=~/Projects/trainingdata/loop30_tokenizer/tokenizer.json

# 6 zero-shot lm-eval tasks (full splits, exact parity with Superintelligence-1)
uv run --with lm-eval hula-bench lm-eval \
  --ckpt "$CKPT" --tokenizer "$TOK" --kernels custom --batch-size 32

# GSM8K + BBH + MBPP-Lua (with 8-sample voting on GSM8K)
uv run hula-bench math-lua run \
  --ckpt "$CKPT" --tokenizer "$TOK" --split full --lua wasm \
  --kernels custom --samples 8

# MATH-500 (greedy pass@1 + maj@4 / maj@8 / pass@8)
uv run --with sympy hula-bench math500 run \
  --ckpt "$CKPT" --tokenizer "$TOK" --split full \
  --kernels custom --samples 8
```

### 3. Run `plasmova/Superintelligence-1` on Hula's coding & reasoning suites (one-time baseline)
```bash
uv run --with transformers --with accelerate --with safetensors \
  hula-bench hf-baseline \
  --model plasmova/Superintelligence-1 \
  --suite math-lua --split pilot --effort medium --lua wasm
```

### 4. Generate side-by-side comparison table
```bash
uv run hula-bench compare \
  --name "Trapdoor-24M-1B" --stage base --pretrain-tok-b 1.0 \
  --lm-eval runs/trapdoor24/.../lm_eval_si1/.../summary.json \
  --math-lua runs/trapdoor24/.../math_lua_v1/full/.../summary.json \
  --math500 runs/trapdoor24/.../math500_v1/full/.../summary.json
```

### 5. Queue the full benchmark suite overnight on `popos` via `hula-q`
Edit the checkpoint path in [queues/examples/eval_vs_si1.yaml](../../queues/examples/eval_vs_si1.yaml) and run:
```bash
uv run hula-q submit queues/examples/eval_vs_si1.yaml --dry-run
uv run hula-q submit queues/examples/eval_vs_si1.yaml
```
