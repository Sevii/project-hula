# Kestrel-25M spectral initialization on one H100

**Completed in about 57 minutes on one H100.** All six Kestrel-25M pilots finished 100,007,936 positions on seed 1729. [Starter results](external_spectral_initialization.md#what-the-completed-h100-screen-showed) · [Recorded curves](../docs/audits/kestrel25_h100_graft_starter_v1.json) · [Shorter-budget results](../docs/results/kestrel25_graft_bc.md). The commands here repeat the original 100M screen.

## Run order and decisions

| Order | Arm | Initialization | What to compare at 100M |
|---|---|---|---|
| 1 | S | Scratch | Establish the reference BPB and measure time per pilot. |
| 2 | Q | Qwen3.5-4B projected embeddings | Advance Q only if it beats both S and Qs. |
| 3 | Qs | Same projected rows assigned to other tokens of similar length | Check how much of the gain depends on the correct mapping. |
| 4 | RE | Pretrained Raptor-50M after 1B positions, embeddings only | Compare RE with S. |
| 5 | RF | Identical RE table plus fitted Prelude and shared Sync layers | Compare RF with RE to isolate the front end, then with S. |
| 6 | ME | Raptor after Path A and M5 alignment, embeddings only | Compare ME with RE for the cumulative donor-stage effect, then with S. |

Qwen had the most exact Hula vocabulary matches and the smallest average loss increase at the larger edit size in the [frozen checkpoint screen](../docs/results/external_graft_screen.md). Nemotron and Inkling did better on token retrieval. This first test prioritizes one controlled training comparison over three uncontrolled donors. The [full plan](external_spectral_initialization.md) retains those donors and the Gemma 4 E2B base/IT follow-up.

For Q and Qs, use 128 columns on 6,850 shared pieces. Fit PCA and match scale on 5,480 pieces. Leave the rest of the tied table at scratch. Qs permutes the projected vectors without fixed points within byte-length groups, pooling lengths of eight or more. The Raptor arms use 64 columns on all 8,192 rows, the same calibration positions and the same fitting procedure. RF also fits the first 64 output rows of `wo` and `w_down` in Prelude and shared Sync. These fits use FP32 activations on CPU with FP64 eigensolves and ridge regression. Expect some drift from the [earlier GPU fit](../docs/results/spectral_graft_results.md#experiment-2--kestrel-25m-spectral-initialization). Differences between Q and RE include changes in coverage and rank.

## Check and launch

Run from the Hula repository root with the Modal profile that has access to the existing read-only v3 data volume. The following command only checks the two local projections against the Linux preflight and reads the remote data manifest.

```sh
.venv/bin/python -B -m scripts.modal_kestrel_starter
```

The next command **starts billable training**. Record the printed batch ID and Modal app ID.

```sh
.venv/bin/modal run --detach scripts/modal_kestrel_starter.py --minutes 115
```

The [launcher](../scripts/modal_kestrel_starter.py) requests one H100, two CPU cores and 16 GiB of host memory. At [Modal's listed rates](https://modal.com/pricing), 115 minutes at the requested allocation is about **$8.65** before storage, image work or additional resources. Actual charges depend on usage. The first pilot took 11.4 minutes including compilation. The next five took 8.2–8.4 minutes each.

- Set `--minutes` from 60 to 120. The deadline starts before remote dispatch. Queueing, staging, kernel checks, evaluation and saves can reduce available training time. The [function timeout](https://modal.com/docs/guide/timeouts) is two hours per attempt. Neither setting caps the invoice.
- The worker verifies v3 shards, BF16 hardware, kernel parity, the evaluation cohort and all six initializations before training. It runs one arm at a time, saves progress after each one and allows no automatic application retries. An existing batch directory blocks replay.
- After S, allow 110% of the slowest completed arm per new arm plus two minutes of reserve. If Q and Qs do not both fit, skip the pair and try RE. A subprocess reaching the final minute is stopped. A slow or interrupted run can leave incomplete comparisons. Never interpret Q without Qs.
- To monitor, use `.venv/bin/modal app logs <app-id> --follow`. A fresh launch allocates a new batch and starts again at S.

## Read the results

Replace the placeholder with the printed batch ID. The second file appears after the first successful pilot.

```sh
batch='replace-with-printed-batch-id'
volume=hula-kestrel25-graft-starter
.venv/bin/modal volume get "$volume" "$batch/status.json" "./$batch-status.json"
.venv/bin/modal volume get "$volume" "$batch/comparison.json" "./$batch-comparison.json"
```

Check `status.json` for completed arms, elapsed seconds and the terminal state (`complete`, `budget_stop`, `interrupted_at_deadline` or `failed`). The volume also keeps `init/manifest.json`, each arm's logs, checkpoints and summary. Count only completed arms with validated curves.

**Primary endpoint** is raw bits per byte (BPB) at step 1,984, measured at 12 cycles on the original 74,643 scored bytes. Lower is better. In `comparison.json`, a negative `bpb_deltas.Q_minus_Qs.1984` favors the aligned Qwen rows. The other reported steps are 611, 1,556 and 1,679 (about 20M, 72M and 80M positions). The [worker](../scripts/kestrel_starter.py) checks the data cursor, depth and training positions at all 15 measurements. It reports final EMA scores and weighted validation separately.

Seed 1729, the ordered v3 pilot schedule, optimizer, tokenizer and random complement stay paired. This screen can nominate a recipe. To claim savings, run a **finished shorter schedule** for the winner and scratch, include the matching shuffle for Qwen, then confirm on fresh seeds with independent documents and Lua retention checks. The [budget test](external_spectral_initialization.md#test-shorter-finished-runs) explains the decision rule. A lead at 20M or even 100M cannot establish that 200M grafted positions replace 1B from scratch.

## Rebuild the local inputs if missing

The staged `outputs/spectral_graft/h100_starter_v1/` directory is ignored by Git. Keep `qwen.pt`, `raptor.pt` and `linux-preflight.json` together. Only the two projection files are mounted as donor inputs. The trainer reads `hula-kestrel-v3-2f623c4b` for data.

Use a fresh output directory on a Linux checkout with the locked environment, original v3 shards and both Raptor run directories under `runs/mantis_raptor/`. The [Raptor preparer](../scripts/prepare_raptor_starter.py) checks both raw checkpoint hashes. The [Qwen preparer](../scripts/prepare_qwen_starter.py) uses the other two donor tables only to reproduce the shared row mask. Reuse a verified cache or fetch the pinned input tables and tokenizers (about 3 GB).

```sh
work=$(mktemp -d)
bundle="$work/inputs"
mkdir "$bundle"
.venv/bin/python -B -m scripts.fetch_graft_embeddings "$work/cache"
.venv/bin/python -B -m scripts.prepare_qwen_starter "$work/cache" "$bundle/qwen.pt"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -m scripts.prepare_raptor_starter
```

Copy the printed Raptor file path into the command below. Run the CPU check on Linux so the seeded weights reproduce the original Linux initialization.

```sh
cp /path/printed/by/preparer/raptor.pt "$bundle/raptor.pt"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -m scripts.kestrel_starter cpu-check \
  --root "$work/check" --inputs "$bundle" \
  --data "$HOME/Projects/hula_shards/shards_8k_kestrel_v3"
cp "$work/check/init/manifest.json" "$bundle/linux-preflight.json"
```

Place the three files together in `outputs/spectral_graft/h100_starter_v1/` on the launch machine and repeat the read-only check. Rebuilding can change archive hashes, so always use the report produced with those exact inputs.
