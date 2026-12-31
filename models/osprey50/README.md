# Osprey-50M (`osprey50`)

Osprey-50M extends Project Hula's `50,068,592`-parameter two-gear `Mantis-Raptor` architecture to **32,768 tokens** using bounded `1,024`-token local sliding windows, a separate 32-dim FP32 global RoPE table (`base = 1,000,000`), verifiable explicit `<work>` scratchpads, and native CUDA **Read Once, Loop Many (ROLM)** routing on eligible scratchpad predictions.

- **Design specification:** [docs/model_concepts/osprey50_concept.md](../../docs/model_concepts/osprey50_concept.md)
- **Training schedule & runbook:** [plans/osprey50_training_schedule.md](../../plans/osprey50_training_schedule.md)

## Package Layout

| Module | Responsibility |
|---|---|
| `config.py` | `Osprey50ModelConfig`, `ROLMConfig`, control-ID contract (`0..7`), `OspreyStageSpec` |
| `cache.py` | `Osprey50KVCache` (5 bounded 1K local ring buffers + 1 full 32K global bank = `37 MiB` BF16 @ 32K) and `ROLMSummaryState` |
| `kernels/` | `osprey_rolm_refresh` & `osprey_rolm_route` (`ref`, `torch`, and native CUDA `rolm_ops.cu`) |
| `model.py` | `Osprey50Transformer` (FlexAttention sliding windows, compacted/tiled training loss, phase-aware ROLM decode + nonfinite exact fallback, Raptor donor loader) |
| `fork.py` | CLI to fork a raw 1B `Mantis-Raptor` EMA checkpoint into an Osprey-50M init checkpoint |
| `dataset.py` | 4 grounded task families (`shipment_join`, `pointer_path`, `ledger_correction`, `lua_state_trace`), counterfactual triples, and independent ID-level trace verifier |
| `data.py` | Versioned `osprey_packed_v1` format, special-literal escaping, per-example 50/50 work/answer normalization, and paired `OspreyStageLoader` |
| `prepare_data.py` | Multi-length dataset & disjoint dev/test eval split builder |
| `schedule.py` | Audited curricula: `pilot_8k` (`1,526` updates / `100M` pos), `scratch_32k` (`15,259` updates / `1.000B` pos), `adapt_32k` (`3,815` updates / `250M` pos) |
| `train.py` | Multi-length trainer with MuonAdamW, EMA, short-context regression tracking, and bit-exact resume |
| `preflight.py` | 16 GB RTX 5070 Ti readiness gate (CUDA ROLM parity + 20× worst-case `C=12` updates `<= 12 GiB` reserved / `>= 2 GiB` free) |
| `eval.py` | 4-step evaluation suite (useful-context controls, ROLM/depth ablations, teacher-forced KL audit, clustered 95% paired bootstrap CIs) |

## Quick Commands

```sh
# Audit training schedules
.venv/bin/python -m models.osprey50.schedule --recipe pilot_8k
.venv/bin/python -m models.osprey50.schedule --recipe scratch_32k

# Run all CPU unit & integration tests
.venv/bin/python -m pytest -q models/osprey50/tests tests/test_osprey50_concept.py

# Submit 8K pilot pipeline to popos via hula-q
uv run hula-q submit queues/osprey50_pilot_8k.yaml --dry-run
```
