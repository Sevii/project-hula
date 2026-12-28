# Mantis-Raptor-Adaptive

Mantis-Raptor-Adaptive adds a lightweight 3-class early-exit controller on top of a frozen [Mantis-Raptor](../mantis_raptor/README.md) checkpoint to decide after six cycles whether to exit or continue to nine. See [mantis_raptor_adaptive_concept.md](../../docs/model_concepts/mantis_raptor_adaptive_concept.md).

| Controller | Added parameters | Stored parameters |
|---|---:|---:|
| `scalar` (regression ablation) | 522 | 50,069,114 |
| `linear` (3-class) | 1,566 | 50,070,158 |
| `mlp` (32-wide 3-class, default) | 16,803 | 50,085,395 |

## Features & runtime modes

- 521 FP32 features at cycle 6: `RMS(p_6)` (512) + 4 static lane features (`scale`, `spread`, `concentration`, `disagreement`) + 5 cycle-`5 → 6` dynamical features (`lane_movement`, `pool_cos`, `anchor_cos`, `a_switched`, `b_switched`).
- Runtime controls via `adaptive_mode`: `"auto"`, `"force_shallow"`, `"force_deep"`, `"force_deep_with_sync"` (isolates `.item()` host-sync overhead), and `"random"` (seeded matched-budget baseline).

## Local tests

```sh
.venv/bin/python -m pytest -q models/mantis_raptor_adaptive/tests
```
