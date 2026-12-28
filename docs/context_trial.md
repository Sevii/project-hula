# Mantis context trial

Run **the same 1,000 development episodes per checkpoint**. The comparison covers Prime, Hive and Raptor after M5 alignment. This is the first executable subset of the [long-context plan](../plans/long_context_benchmarks.md). It is separate from the planned frozen test and transfer sets.

| Track | Episodes | Current scope |
|---|---:|---|
| Live conversation | 250 | Room changes, stock, delivery and order clarification. Four to six short responses |
| Synthetic reading | 300 | Five-option questions about archives, teams, shipment arithmetic, chronological records and publication rules |
| Lua 5.4 | 150 | Read fixture files and compute an answer |
| Bash | 150 | Investigate the same files using Bash and BusyBox |
| SQLite | 150 | Query the same underlying records using a fresh SQLite database |
| **Total per model** | **1,000** | **3,000 episodes for a complete comparison** |

These are 240 underlying generated scenarios. Conversations have 80 matched triples and 10 standalone episodes. Reading has 100 triples. There are 50 sandbox triples repeated across the three interfaces. Each triple contains a base case, a changed fact that changes the answer and an irrelevant edit that preserves it. Keep the data out of training. Repetition within a group matters when interpreting scores.

## Prepare on the evaluation machine

Use the Hula root and the project Python 3.12 environment. The first command builds the private roster in `data/eval/context_v1/trial/`. Skip it if already built. The bundle contains answers, branch histories and fixtures. Only the current rendered prompt goes to the model.

```sh
uv run hula-bench context build --seed 1729
uv run hula-bench context audit
sh scripts/build_context_workers.sh podman
uv run hula-bench context probe --runtime podman
```

The default roster digest is `c5d08cb8110d20e01a4d58e1d0e7630a462b3e91db1cc696618cc633767d95ec`. The audit verifies the tokenizer, roster, counts, edit relationships, interface parity and static prompt budgets. The longest reading prompt plus its eight-token answer cap takes 1,899 positions with Hula's Lua SFT tokenizer. Live inputs are counted again at each turn. The default budget is 2,028 tokens at nine cycles.

The image build needs base images and packages. The trial uses local image IDs and disables runtime pulls. Build on the host that runs inference. Docker is an alternative argument to the build script and `--runtime`. The local integration checks used Podman. Probe the selected runtime before scoring.

## Run after post-training

The [GPU queue manifest](../queues/mantis_context_trial.yaml) uses the project naming convention for the three M5 final EMA paths. Confirm the Hive and Raptor paths against the actual training outputs. The queue builds the roster on the target machine if absent. Its GPU job checks the pinned digest. Submit only after the three trusted checkpoints and workers are present.

```sh
uv run hula-q submit queues/mantis_context_trial.yaml --dry-run
uv run hula-q submit queues/mantis_context_trial.yaml
```

For a direct run, set the environment variables below to trusted checkpoint files. The CLI validates the architectures, final step, M5 stage, EMA flag, context and tokenizer before starting any of the three runs.

```sh
uv run hula-bench context trial \
  --prime "$PRIME_EMA" --hive "$HIVE_EMA" --raptor "$RAPTOR_EMA" \
  --runtime podman --device cuda --kernels custom --context 2028 --depth 9 \
  --out runs/context_v1/mantis_m5_c9 --resume
```

The comparison writes `comparison.json` after all three reports pass replay. Each model directory holds `run.json`, one atomic record per episode under `items/`, and `summary.json`. Resume replays completed episodes and skips generation for them. A changed roster, checkpoint digest, runtime image, runner revision or inference setting requires a new output directory. Keep the original revision to reproduce prior runs.

Use `run` for a small wiring check on any trusted, compatible Hula checkpoint. This bypasses the three-model M5 gate. Use `--fixed` with conversation to score only the final turn of the first verified branch. Omit it to play live. A limit is a debugging subset and can separate matched cases.

```sh
uv run hula-bench context run --ckpt "$CKPT" --suite conversation --limit 3 --out runs/context_v1/check
uv run hula-bench context verify --out runs/context_v1/check
```

## Interpretation and limits

- **Conversation** uses enumerated valid paths. The first valid choice selects the branch. Users can ask for a word, a number or a name. The model gets one retry on each intermediate turn. A wrong initial choice after retry ends the episode. Later mistakes are recorded even if the final answer is right. The primary score requires all requests resolved. `perfect` excludes retries, and `final_correct` isolates final-answer accuracy.
- **Reading** accepts the requested letter, ignoring surrounding whitespace and case. The default roster contains no real books. These synthetic cases test evidence lookup, combinations and exceptions. They do not measure the full range of literary or argumentative comprehension.
- **Tools** accept `RUN` on line one and a program on subsequent lines, or `FINAL` followed by the answer. Use EOS to finish. No partial action executes at the generation cap. At most eight attempts precede a final-only request. Two consecutive malformed responses end the episode. Each action has a 128-token generation cap, at most 128 visible result tokens and a 16 KiB raw output limit. A final-only response has a 64-token cap. SQLite returns up to 25 rows. Successful final answers receive credit regardless of how many actions were used, including zero. Interpret final accuracy alongside attempts and matched-group scores.
- **Isolation** uses a fresh, local, unprivileged container for each command, with no network, host directories or runtime socket mounted. Lua exposes `ls()` and `read(path)`. Bash works on disposable copies in writable scratch space. SQLite is query-only. Changes and local variables expire after each action. The worker limits CPU, processes, memory and output. This is for controlled local experiments. Production isolation for untrusted users has not been assessed.
- **Reports** include correct counts, terminal status, matched triples solved, cumulative prompt and generated tokens, attempts and peak window use. `macro_accuracy` equally weights the three suites. Reading and sandbox each average their active tracks. Compare raw counts separately. Replay checks grading against recorded replies and observations, without rerunning code. It cannot prove a recorded observation came from a particular command.

## Reviewed book import

Build a **different** development bundle with `context build --books PATH --bundle NEW_DIR`. Pass that bundle explicitly to audit and run. Every three reviewed questions replace one synthetic triple, leaving 300 reading items. The pinned queue manifest is for the default roster only.

Provide UTF-8 JSONL with 3–300 items in multiples of three. Each row needs a unique string `id`, `split` equal to `dev`, `work`, `edition`, `source`, `rights`, `authoring_model` identifying Luna, `reviewer`, `passage`, its UTF-8 `passage_sha256`, `stem`, five distinct `options`, matching `answer` and `blind_answer` letters A–E, and `evidence` containing exact passage substrings. Keep the reviewed source file with its bundle. The importer checks packet consistency. Source permissions, independent review, work-level splits and contamination checks remain upstream responsibilities.

## Checks

```sh
uv run --group dev python -m pytest tests/test_context_trial.py tests/test_context_mantis.py
HULA_CONTEXT_RUNTIME=podman uv run --group dev python -m pytest tests/test_context_trial.py -k containers
```

The coordinator test uses scripted responses, and the architecture tests use temporary reduced-width models. Neither is a result for a trained Mantis checkpoint.
