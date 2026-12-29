# Math, logic and Lua evaluation

See the [Shrew16 prompt pilot](../results/math_lua_pilot.md) for plain versus SFT chat results and the [smoke and diagnostic results](../results/math_lua_smoke.md) for verified repeats.

The [question audit](../reviews/math_lua_quality.md) checks source keys, Lua test behavior and all six option orders. Use `.venv/bin/python scripts/review_math_lua_pilot.py "$PILOT"` to report the separate 468-item reviewed score from an existing pilot directory.

Run `math_lua_v1` from the Hula root in a separate process after training. It accepts trusted native Loop30, ProbeLoop50, Shrew16 and Gecko50 checkpoints. [Quick and Mid](evaluation.md) remain the retention suites. This evaluator never reads the blind instruction panel.

| `--split` | Items | Use |
|---|---:|---|
| `smoke` | 25 | Five pilot questions per core task. Verify twice. |
| `pilot` | 596 | 100 per core task plus 96 diagnostics. Use this for development. |
| `diagnostics` | 96 | Arithmetic, paired swaps, Lua output and expression completion only. |
| `confirm` | 1,966 | Disjoint remainder. Lock the checkpoints and protocol before use. |
| `full` | 2,466 | All 1,319 GSM8K, 750 BBH and 397 MBPP-Lua items. |
| `bbh3` | 300 | Separate three-shot comparison on the BBH pilot IDs. |
| `humaneval` | 161 | Additional HumanEval-Lua transfer test. |

## Use the frozen bundle

The local bundle is `data/eval/math_lua_v1/`. Its manifest SHA-256 is `28ae86529cf083c994c089541713d6b72c1c7d8527665e64d5570825366847f8`. Copy the whole directory, Hula source and `data/lua_sft/lua.wasm` to the evaluation machine. Keep prompts, keys and individual results private and outside training. No benchmark checkouts or network are needed at scoring time.

The following commands use the installed Hula environment and the explicit Lua 5.4 WASM backend. Use the same backend across a comparison. The final line of a successful run is its output directory.

```bash
PY=.venv/bin/python
EVAL=shared.evaluation.math_lua
TOK="$HOME/Projects/trainingdata/loop30_tokenizer/tokenizer.json"
BASE=runs/shrew16/shrew16_1B/ckpt_final.pt
CHILD=runs/shrew16/shrew16_sft_v9_ep1/ckpt_final.pt

"$PY" -m "$EVAL" probe --lua wasm

run_shrew_math_lua() {
  "$PY" -m "$EVAL" run --device cuda --ckpt "$1" --split "$2" \
    --tokenizer "$TOK" --lua wasm \
    --tokenizer-sha256 de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d
}

run_shrew_math_lua "$BASE" smoke
run_shrew_math_lua "$BASE" smoke
```

Use the printed directories as `SMOKE_A` and `SMOKE_B`. Expect `repeat_verified` of 25 and `unavailable` of 0. The first argument to a checkpoint comparison is the candidate. The second is the baseline.

```bash
"$PY" -m "$EVAL" compare "$SMOKE_A" "$SMOKE_B" --mode repeat
run_shrew_math_lua "$BASE" pilot
run_shrew_math_lua "$CHILD" pilot
# Set CHILD_PILOT and BASE_PILOT to the matching pilot directories.
"$PY" -m "$EVAL" compare "$CHILD_PILOT" "$BASE_PILOT"
```

For Gecko50 supply its own tokenizer, then run the same command at `--passes 1` and `--passes 2`. Compare using `--mode depth`. The depth must change and weights must match. Use `--mode architecture` for different architectures or tokenizer families. Compare answer likelihood only within a tokenizer. Set `--chat` for a separate pilot with Hula’s supervised fine-tuning wrapper. The `compare` command requires matching prompt formats.

```bash
"$PY" -m "$EVAL" run --split pilot --ckpt runs/gecko50/gecko50_1B/ckpt_final.pt \
  --tokenizer "$HOME/Projects/trainingdata/gecko50_tokenizer/tokenizer.json" \
  --passes 1 --lua wasm
```

By default the device is CUDA when available, otherwise CPU. A legacy checkpoint without a recorded digest or accessible training tokenizer requires `--tokenizer-sha256` from its training records. The runner checks every selected prompt plus its generation cap before inference and never crops an input. The three-shot split needs up to 1,399 positions with the local Shrew16 tokenizer. Core prompts plus budgets need at most 474 with that tokenizer.

## Choose Lua execution explicitly

- `--lua docker --image LOCAL_IMAGE` uses a local Docker image providing `lua5.3`, such as the MultiPL-E evaluation image. Probe it with the same flags first. Docker must be reachable at `/var/run/docker.sock`. The grader resolves the image ID locally, never pulls, and uses one restricted, disposable container per candidate.
- `--lua wasm` uses Node, the pinned Lua 5.4 WASM binary and no host Lua interpreter. This is a separate protocol from Docker. Both use the pinned MultiPL-E LuaUnit 3.4 source shipped with the bundle. The worker loads the generated function and the original tests in separate environments. The trusted harness dispatches the test function and counts successful LuaUnit comparisons. Missing process, file and module APIs can affect programs that depend on them.
- Omitting `--lua` leaves public execution unavailable. Expression diagnostics use WASM independently. A failed sandbox probe or worker error suppresses the affected task score and any dependent aggregate. Candidate errors, timeouts, empty completions and cap hits count as misses when grading is available.

```bash
"$PY" -m "$EVAL" probe --lua docker --image "$IMAGE"
"$PY" -m "$EVAL" regrade "$RUN" --lua docker --image "$IMAGE"
"$PY" -m "$EVAL" merge "$PILOT" "$CONFIRM"
```

Regrading writes a new result directory from the original generations. It cannot serve as an independent repeat. Merge requires matching plain pilot and confirmation runs, excludes diagnostics and verifies full coverage. Combined timings sum item work and exclude process startup. Use `--output DIR` to override the run root.

## Read a scorecard

Under `eval/<step>/math_lua_v1/<split>/<timestamp>/`, `run.json` records inference settings and hashes. `generations.jsonl` contains raw text, token IDs, the usable completion, stop, timings and separate likelihood diagnostics. `items.jsonl` has individual grades. `summary.json` reports task counts, rates as fractions, error types, selected failed IDs, timings and peak GPU memory. Multiply rates by 100 for percentages. Pilot work estimates extrapolate per task and exclude startup.

- **Math** uses exact final decimal equality. `last_number_hit` is a separate, looser diagnostic. A number inside a calculation alone cannot pass strict grading.
- **Logic** averages the three direct BBH accuracies. `rank_hit` uses summed log probabilities of canonical labels with a leading space and newline. Check invalid outputs and label counts against `constant_logic`. On the full set the fixed answers True, B and B yield 41.2%.
- **Lua** requires one greedy completion passing every translated assertion. Inspect `status` and `valid` alongside pass@1. The optional overall score weights math, logic and Lua equally. Diagnostic scores, three-shot runs and HumanEval stay separate.
- **Paired comparisons** report wins, losses, ties and candidate-minus-baseline percentage points with 2,000 paired bootstrap draws within each task, keeping repeated descriptions together. For identical outcomes, a zero-width bootstrap interval gives no evidence of equivalence. Check individual zero-hit upper bounds and sample sizes.

## Rebuild on the source machine

Use Python 3.12 with the Hula dependencies, PyYAML, Node, the pinned WASM file and the existing `data/eval/sources/gym.jsonl` export. The [builder](../../scripts/prepare_math_lua.py) reads clean pinned repositories under `../llms/mathandlua` and `../llms/lm-evaluation-harness`. Use `--sources`, `--harness` and `--gym` for other locations. The destination must be new.

```bash
uv run --with pyyaml python -B scripts/prepare_math_lua.py --out data/eval/math_lua_rebuild
cmp data/eval/math_lua_v1/manifest.json data/eval/math_lua_rebuild/manifest.json
```

The manifest records file and source hashes, split IDs, prompts policy, supported translations, diagnostic runtime and SFT screening. A change of runtime or local SFT availability can change the manifest. The local freeze found zero exact normalized matches and zero shared 12-word spans against 24,100 v9 and Smol user turns. Pretraining overlap remains unverified.

Strict translation omitted MBPP 115, 473 and 582 because of unsupported sets. The other 397 items retain 1,233 assertions. HumanEval retains 1,130 assertions across 161 items. The original tests are preserved, including 16 problems using the unbound identifier `None`, which reads as nil. This can drop dictionary entries in MBPP 465, lose a trailing element in MBPP 744 or leave a hole in an expected table in HumanEval 136. See `review_none` in the manifest. Treat the suite as a Hula protocol with fixed prompts, budgets and restricted runtimes.
