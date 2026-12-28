# Mantis-Raptor

Raptor uses **50,068,592 parameters** and two separate banks of 32 experts. At each cycle, Gear A fetches context and selects two experts. Gear B compares the resulting lanes and selects two more. Both decisions are per position. A single signed write sends Gear B's combined dense and routed update back to the four lanes.

The [model](model.py) implements the [Raptor design](../../docs/model_concepts/mantis_raptor_concept.md). It shares the [training recipe](../../MANTIS50_TRAINING_PLAN.md) and [trainer](../mantis50/training.py) with Hive. The GPU checks discarded their weights. Transfer and reasoning quality remain open questions.

## Start with the 100M pilot

### One L40S on Modal

The [Modal launcher](../../scripts/modal_raptor.py) uses the same 100M schedule as
the desktop pilot. It reuses the [staged v3 data](../../docs/modal_hive.md#first-use-in-a-workspace)
read-only and writes to `hula-raptor-runs` under
`/mantis_raptor/mantis_raptor_pilot_100m_l40s_v1`. Launch from the repository root.

```sh
uv run modal run --detach scripts/modal_raptor.py
uv run modal app logs <app-id> --follow
uv run modal volume ls hula-raptor-runs /mantis_raptor/mantis_raptor_pilot_100m_l40s_v1
```

The first command starts one billable L40S with a three-hour timeout per attempt.
The worker checks the GPU, Sinkhorn gradients, Gear B kernels and both expert
banks before training. The trainer checks the shard hashes and physical data
budgets, then initializes fresh weights with seed 1729. Both banks log routing
statistics separately. Review `a_load_max` and `b_load_max` at the end of warmup.

After a stopped run with a raw checkpoint, use
`uv run modal run --detach scripts/modal_raptor.py --resume` from the same
snapshot. Keep one writer per run directory. The worker also recovers the
latest raw checkpoint on Modal preemption. Look for `summary.json` after both
final validations.

### Extend the Modal pilot to 1B

Once the pilot has written `ckpt_final.pt` and `summary.json`, launch the
continuation from the same training snapshot with the 1B launcher enabled.

```sh
uv run modal run --detach scripts/modal_raptor.py --continue-to-1b
```

This uses one L40S with a ten-hour timeout per attempt. Outputs go to
`hula-raptor-runs` under `/mantis_raptor/mantis_raptor_continue_1b_l40s_v1`.
The raw checkpoint restores both expert banks, the optimizer, RNG and data
cursors at step 1,984. The [continuation schedule](../mantis50/continuation.py)
ramps learning rates back up over 27M positions, switches from six to twelve
cycles at 650M and starts a fresh EMA during cooldown at 800M. Including the
pilot, the last full batch ends at 1,000,013,824 positions (step 15,717).

The first new recovery checkpoint is `ckpt_step_2000.pt`. After an interruption
with a saved checkpoint, add `--resume` to the command above. Check that the
previous worker has stopped before restarting.

### Training desktop

The [pilot](../../queues/mantis_raptor_pilot_100m.yaml) and [fresh 2B run](../../queues/mantis_raptor_full_2b.yaml) are separate jobs on the training desktop. Both use the pinned v3 tokenizer and shards, seed 1729, 2,048 positions per row, BF16 autocast and Muon with AdamW for the routers. Each step accumulates four microbatches of four rows, then eight after the batch ramp. Activation checkpointing is off. The trainer writes recovery checkpoints independently of this setting.

| Event | Pilot | Full |
| --- | ---: | ---: |
| Scheduled positions | 100,007,936 | 2,000,027,648 |
| Optimizer steps | 1,984 | 39,674 |
| Finish learning-rate warmup | 3M | 60M |
| Switch easy splits to full | 20M | 400M |
| Ramp from 32,768 to 65,536 positions | 30,015,488 | 600,047,616 |
| Grow from six to twelve cycles | 65M | 1.3B |
| Start EMA and shuffled 6/9/12 cooldown | 80M | 1.6B |
| Raw checkpoint interval | 250 steps | 2,000 steps |

The following checks leave the queue unchanged.

```sh
.venv/bin/python -m pytest -q models/mantis_raptor/tests models/mantis50/tests maze_loop_fuel/test_raptor.py tests/test_mantis50_data.py
.venv/bin/hula-q doctor --json
.venv/bin/hula-q submit queues/mantis_raptor_pilot_100m.yaml --submitted-by agent --dry-run --json
.venv/bin/hula-q submit queues/mantis_raptor_full_2b.yaml --submitted-by agent --dry-run --json
```

This command **launches the pilot** from a snapshot.

```sh
.venv/bin/hula-q submit queues/mantis_raptor_pilot_100m.yaml --submitted-by agent --json
```

Find the outputs under `runs/mantis_raptor/mantis_raptor_pilot_100m_v1/` on the desktop. Use a trusted raw checkpoint to recover an interrupted run with the same name, or give it a fresh name to branch. For example, use this command in a recovery job.

```sh
python -m models.mantis_raptor.train --run-name mantis_raptor_pilot_100m_v1 \
  --resume-from runs/mantis_raptor/mantis_raptor_pilot_100m_v1/ckpt_step_500.pt
```

`ckpt_stable.pt` is the pre-cooldown state. `ckpt_final.pt` contains the final raw model, both balancing biases, optimizer, loader, schedule, EMA and RNG state. Use `ckpt_final_ema.pt` for evaluation. The trainer verifies the manifest, physical row budgets, training settings and saved cursors before it resumes.

## GPU readiness

The [v1 measurements](../../docs/audits/mantis_raptor_preflight_v1.json) on the 16 GB RTX 5070 Ti include a kernel warmup followed by one 32,768-position update per depth with the optimizer and EMA resident. Rates exclude data loading, validation and checkpoint writes.

The [v2 preflight](../../queues/mantis_raptor_preflight.yaml) requires the pilot configuration to fit, including four rows per microbatch and activation checkpointing off. It runs document isolation, routing and decode checks on that configuration. The first-token BF16 comparison fails above 0.008 mean absolute logit error or 0.03125 maximum error. It also verifies that with the routed output zeroed, disabling Gear B's experts leaves the dense result identical on the Torch and custom paths.

| Rows per microbatch | Activation checkpointing | C6 positions/s | C9 positions/s | C12 positions/s | C12 allocated / reserved MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| **4** | **Off** | **51,647** | **39,523** | **31,561** | **14,165 / 14,340** |
| 2 | Off | 47,672 | 36,728 | 29,638 | 7,830 / 7,950 |
| 4 | On | 43,521 | 33,204 | 26,421 | 4,967 / 5,104 |
| 2 | On | 38,444 | 28,934 | 22,933 | 2,938 / 3,090 |

Use `--micro-batch-size 2` for a new run if GPU headroom is limited. This preserves global batch sizes and adjacent training pairs. To repeat the preflight, use a new filename for both the artifact and the output argument.

- The accelerated Gear B output and gradient differed from the FP32 reference by at most 2.39e-7 and 9.54e-7 respectively. The sparse BF16 grouped dispatch had 0.173% relative output error and at most 0.234% relative gradient error against explicit expert gathers.
- On an 8,192-position validation batch, the A and B expert modules averaged 1.34 and 0.86 ms per cycle. These intervals include routing, projections and reduction. A also includes its shared expert.
- Prompt prefixes require zero cycles. Only the last prompt position and generated tokens run the requested depth. The six-bank cache uses 12 MiB at batch one and length 2,048. At nine cycles, steady decoding measured 122.5 and 120.9 tokens/s for 512- and 1,920-token prompts. The maximum cached versus full BF16 logit difference was 0.0078125.

## Inspect the second router

**Watch concentration during warmup.** The stress test applied peak learning rates immediately. On its fourth update with the selected settings, the busiest A expert received 28.6% of A assignments. The busiest B expert received 34.5% of B assignments and one B expert was unused. Review the pilot's normal warmup before deciding on a full run.

- `metrics.jsonl` reports load entropy, maximum and minimum share, and inactive experts separately for A and B. Padding and checkpoint recomputation contribute no extra votes.
- Full checks in `evals.jsonl` report per-domain losses at 6, 9 and 12 cycles. The `routing` entry uses the first fixed validation batch at nine cycles. It records changes in the unordered selected pair between consecutive cycles, and the RMS and cosine of the two Gear B updates.
- The [maze evaluator](../../maze_loop_fuel/evaluate.py) adds three Raptor probes. `disable_routed_b` skips only the expert contribution and keeps the same controller, dense comparison and writeback. `freeze_first_b` keeps the first pair and recomputes the mixture weights. `flip_diff_fixed_b` flips the gate input while replaying both IDs and weights from the baseline.

For a direct intervention on a loaded model, capture and replay the same positions at the same depth.

```python
import torch
from models.mantis_raptor import RaptorRouting

model.eval()
trace = []
with torch.no_grad():
    baseline = model(ids, cycles=9, compare_options=RaptorRouting(capture=trace))[0]
    flipped = model(
        ids,
        cycles=9,
        gear="flip_diff",
        compare_options=RaptorRouting(replay=tuple(trace)),
    )[0]
```
