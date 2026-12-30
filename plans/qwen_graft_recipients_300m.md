# Does Qwen initialization still help Kestrel-50M at 300M?

**Completed.** [Results and learning curves](../docs/results/kestrel50_qwen_300m.md) · [Audit](../docs/audits/kestrel50_qwen_300m_v1.json). Qwen improved BPB on both validation sets. Lua execution declined by 11 pairs, with a paired interval spanning zero.

**Two runs total. One seed (1730). One Modal H100.** The decision is whether the Qwen graft is worth pursuing for Kestrel-50M. Stop after this pair and review the result.

The [25M pilot](../docs/results/kestrel25_graft_bc.md) found a benefit from initializing with Qwen before training. The [earlier 50M screen](../docs/results/external_graft_screen.md) edited checkpoints after training. This test gives the larger Kestrel the full training run to adapt.

| Run | Initialization | Training positions |
|---|---|---:|
| A | Standard Kestrel-50M scratch | 300M |
| B | Same starting weights with the Qwen3.5-4B embedding graft | 300M |

## Change one thing

Clone the same seeded model. In B, use the [existing Qwen projection](../scripts/kestrel_starter.py) and [pinned input hashes](../docs/audits/kestrel25_300m_preflight.json). Match scale on the 5,480 fit rows and replace the first 128 columns of the tied input and output table for 6,850 shared tokens. Check that every other weight matches A. Train all weights in both runs.

Use identical data order, optimizer settings, progressive depth sequence and cooldown from 240M. Both runs start fresh and finish at 5,952 updates (300,023,808 positions). Keep the 300M schedule intact. A checkpoint from the earlier 1B run would be at a different point in its learning-rate schedule.

## Make one decision

Compare final raw bits per byte (BPB) at 12 cycles on the original 74,643 held-out bytes and the separately reserved documents. Lower is better. Report `100 × (A − B) / A` for each set. Plot BPB for both runs near 30M, 90M, 150M, 200M, 240M, 270M and 300M to show whether an early lead lasts. These measurements come from the same two runs.

Estimate a 95% interval for the gain on each set by resampling paired documents. This measures evaluation uncertainty for the trained pair. It cannot measure variation across seeds.

- **Promising** if both intervals are above zero and B clears the existing retention checks. Flag more than 0.5% worse weighted loss, more than 1% worse BPB in any domain, or a paired 95% interval wholly below zero on the 600 Lua pairs.
- **Set this recipe aside** if both intervals are below zero or a retention check fails.
- **Inconclusive** otherwise. Report both estimates and stop.

This is a one-seed screen. A win would justify considering a separate test of whether we can cut training by 10%. It would leave the mechanism and actual cost savings open. No other arms or automatic follow-ups are scheduled.

## Readiness and budget

The [worker](../scripts/kestrel50_graft.py) supplies the fresh 300M schedule, initialization and per-document scoring. The [trainer](../models/mantis50/training.py) pauses after one update on each arm. On resume the worker checks the restored weights and data trace. The [Modal launcher](../scripts/modal_kestrel50_graft.py) runs the two arms sequentially, scores both final raw checkpoints and writes the paired comparison.

Allow **2 hours 15 minutes to 2 hours 50 minutes** for both runs and setup, roughly **$10–13** at [Modal's published rates](https://modal.com/pricing). The estimate uses our earlier Kestrel-50M H100 throughput of about 94,390 positions per second plus scoring and setup. It excludes storage and retries.

## Inspect the launched pair

[Modal CPU check](https://modal.com/apps/nicksledgian/main/ap-IieJqbTYdXBBonyJ374WsY) · [H100 run](https://modal.com/apps/nicksledgian/main/ap-Qsy0EK9von7aaNVX0lZOo4) · Batch `8d1026cf970a4534b27e3338dfec5e70`. The CPU check verified 135 original documents and 137 separate reserved documents.

```sh
.venv/bin/modal app logs ap-Qsy0EK9von7aaNVX0lZOo4 --tail 12 --timestamps
.venv/bin/modal volume get hula-kestrel50-graft 8d1026cf970a4534b27e3338dfec5e70/status.json -
```

Under this batch, `S/` and `Q/` contain checkpoint and curve files. The combined `comparison.json` contains both sets of document losses, paired intervals, guardrails and the verdict. The volume is committed between phases.

## Reproduce in a new batch

Stage a snapshot from the repository root. The [staging script](../scripts/stage_kestrel50_graft.py) verifies the pinned donor, tokenizer and Lua sample. The first Modal command runs a CPU check. The second starts another **billable** H100 pair with a 170-minute worker limit.

```sh
bin="$PWD/.venv/bin"
stage=$("$bin/python" -B -m scripts.stage_kestrel50_graft)
cd "$stage"
"$bin/modal" run scripts/modal_kestrel50_graft.py --check-only
"$bin/modal" run --detach scripts/modal_kestrel50_graft.py
```
