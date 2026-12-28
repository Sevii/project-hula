# Mantis-Raptor-Memory

Mantis-Raptor-Memory adds four typed 16-wide QK-RMSNormed retrieval heads over the last **64** completed visible interactions (`16 KiB` extra BF16 KV state at batch 1), a learned "not found" null slot (`v_null = 0`), smooth log-age recency biases, and active read gates at cycles `(2, 5, 8)` (`+131,179` params → `50,199,771` total). See [mantis_raptor_memory_concept.md](../../docs/model_concepts/mantis_raptor_memory_concept.md).

## Forking from Path A EMA

```sh
python -m models.mantis_raptor_memory.fork \
  --donor runs/mantis_raptor/mantis_raptor_1b_stage2_pathA_v1/ckpt_final_ema.pt \
  --output runs/mantis_raptor_memory/pathA_init_v1/ckpt_init.pt \
  --audit-json runs/mantis_raptor_memory/pathA_init_v1/donor_audit.json
```

## Local tests

```sh
.venv/bin/python -m pytest -q models/mantis_raptor_memory/tests
```
