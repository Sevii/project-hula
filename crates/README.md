# Project Hula Rust Crates (`crates/`)

Project Hula uses a small Rust workspace (`Cargo.toml`) for CPU-bound synthetic task generation and high-throughput binary shard packing. Building both binaries in release mode keeps single-GPU training pipelines completely free of Python tokenization bottlenecks.

```bash
cargo build --release
cargo test --offline
```

---

## 1. `hula-synth` — Deterministic Reasoning & Lua 5.4 VM Generator

Source: [`crates/hula-synth/`](hula-synth/)

Generates strictly disjoint training shards (`.jsonl.zst`), `val_id`, `val_ood`, a 2D pointer-chasing difficulty grid, and paired `(base, relevant_edit, irrelevant_edit)` edit-sensitivity triples with zero prompt leakage (`ChaCha8Rng`, deterministic by `--seed`).

### Modes

| Mode | Flag | What It Generates |
| --- | --- | --- |
| **Algorithmic Synth** | `--mode synth` | Multi-step arithmetic, Dyck/counter tracking, $S_5$ permutations, variable tracking, and 2D pointer-chasing grids (`--structured` emits `{"prompt", "answer", "meta"}` for role-weighted packing). |
| **Lua 5.4 Direct Execution** | `--mode lua-exec` | Six procedural Lua 5.4 program families (truthiness, numeric loops, local functions, table pointers, built-ins, local state) across depths `D1–D3` (ID) and `D4` (OOD, `9–14` ops). Add `--emit-trace` to include compact step-by-step execution traces for Loop-Fuel iCoT training. |

### Example Usage

```bash
# Generate structured algorithmic synth data + eval splits
./target/release/hula-synth \
  --mode synth --structured \
  --out-dir data/synth_out \
  --train-bytes 200000000 --seed 20261222

# Generate procedural Lua 5.4 direct-execution tasks with compact step traces
./target/release/hula-synth \
  --mode lua-exec --emit-trace \
  --out-dir data/lua_exec_out \
  --train-bytes 100000000 --seed 20261222
```

---

## 2. `hula-pack` — Parallel `uint16` Binary Shard Packer

Source: [`crates/hula-pack/`](hula-pack/)

Tokenizes `.jsonl` / `.jsonl.zst` corpora in parallel via `rayon` + Hugging Face `tokenizers` and writes memory-mapped `uint16` `.bin` shards (vocab `<= 65,535`) alongside a verified `manifest.json`.

### Packing Modes & Sidecars

| Feature | Flag | Purpose |
| --- | --- | --- |
| **Flat Stream** | `--pack-mode stream` | Legacy continuous token stream separated by `<\|eos\|>`. |
| **Whole-Doc Binpack** | `--pack-mode binpack --block-size 2048` | Packs complete documents into exact `T + 1` stride blocks padded with `<\|pad\|>` for zero cross-document attention leakage under intra-document causal masking. |
| **4-Role Sidecars** | `--emit-roles` | Writes a parallel `uint8` `.role.bin` file (`0=pad`, `1=prompt`, `2=answer`, `3=eos`) enabling answer-upweighted pretraining loss (e.g. `w_prompt=0.25, w_answer=6.0, w_eos=1.0`). |
| **Lockstep Twin Packing** | `--paired-mode` | Packs counterfactual `{pair_id, a, b}` pairs into aligned `twin_a/` and `twin_b/` shard directories so both sides enter the same training microbatch. |

### Example Usage

```bash
# Pack whole-document 2,048-token blocks with 4-role loss sidecars
./target/release/hula-pack \
  --tokenizer "$HULA_DATA_DIR/loop30_tokenizer/tokenizer.json" \
  --inputs data/lua_exec_out/train \
  --out-dir "$HULA_SHARDS_DIR/shards_8k/lua_exec_2048" \
  --domain lua_exec \
  --pack-mode binpack --block-size 2048 --emit-roles
```

**Further reading:** [docs/guides/custom_training.md](../docs/guides/custom_training.md) · [docs/guides/trainingdata.md](../docs/guides/trainingdata.md)
