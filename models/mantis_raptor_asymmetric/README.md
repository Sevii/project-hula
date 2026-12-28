# Mantis-Raptor-Asymmetric

Mantis-Raptor-Asymmetric redistributes Raptor’s 64 routed experts across Gear A and Gear B (`32/32`, `A48` `48/16`, `B48` `16/48`) while holding stored parameters (`50,068,592`) and nominal training FLOPs (`418.80 MFLOPs/pos` at nine cycles) constant. See [mantis_raptor_asymmetric_concept.md](../../docs/model_concepts/mantis_raptor_asymmetric_concept.md).

## Key features

- Independent Gear A (`n_routed_experts`) and Gear B (`n_compare_experts`) bank sizes.
- Optional deterministic common 64-record initialization (`--common-init-seed 1729`) so expert `global_id` draws are identical across partitions.
- Per-bank scaled (`sqrt(32 / E)`) and zero-centered load-balance bias updates, logging bank-relative peak load `E × load_max`.

## Local tests

```sh
.venv/bin/python -m pytest -q models/mantis_raptor_asymmetric/tests
```
