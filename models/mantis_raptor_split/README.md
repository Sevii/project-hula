# Mantis-Raptor-Split

Mantis-Raptor-Split extends [Mantis-Raptor](../mantis_raptor/README.md) with zero-initialized Gear B write corrections so the dense update and routed experts can write to different lanes. See the [design concept](../../docs/model_concepts/mantis_raptor_split_concept.md).

| Form | Added parameters | Stored parameters | Max ΔL rank |
|---|---:|---:|---:|
| `gain` | 4 | 50,068,596 | 2 |
| `bias` | 4 | 50,068,596 | 2 |
| `key` | 36 | 50,068,628 | 2 |
| `qk` | 68 | 50,068,660 | 2 |
| `full` (default) | 196 | 50,068,788 | 3 |

## Forking from the raw 1B Raptor donor

Create a verified zero-initialized Split checkpoint and audit donor write saturation (`|z|`, `1 − w²`, `b_update_cosine`) before launching Path A:

```sh
python -m models.mantis_raptor_split.fork \
  --donor runs/mantis_raptor/mantis_raptor_continue_1b_l40s_v1/ckpt_final.pt \
  --output runs/mantis_raptor_split/mantis_raptor_split_1b_init_full/ckpt_init.pt \
  --split-form full \
  --audit-json runs/mantis_raptor_split/mantis_raptor_split_1b_init_full/donor_audit.json
```

Pass the resulting checkpoint to `scripts/run_loop_fuel_release.py --init-from ...` or submit [queues/mantis_raptor_split_1b_pathA_compare.yaml](../../queues/mantis_raptor_split_1b_pathA_compare.yaml).

## Evaluation interventions

Use `SplitRouting` to test reliance on separate writes after training:

```python
from models.mantis_raptor_split import SplitRouting

# Tie v1 = v2 = w (reverts Gear B to a single shared lane write)
logits_tied = model(ids, cycles=9, compare_options=SplitRouting(tie_writes=True))[0]

# Disable only per-expert offsets δb_exp while keeping Q/K + lane bias corrections
logits_qk = model(ids, cycles=9, compare_options=SplitRouting(disable_expert_offsets=True))[0]
```

## Local tests

```sh
.venv/bin/python -m pytest -q models/mantis_raptor_split/tests
```
