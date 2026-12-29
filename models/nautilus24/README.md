# Nautilus-24M (`nautilus24`)

> **The short version:** Nautilus-24M is a **24,681,352-parameter** (`47.08 MiB` BF16 — `-0.61%` parameter-matched to `Trapdoor-24M`) **Chambered Dual-Stack Pushdown Burrow**. It replaces unordered 4-lane Sinkhorn `mHC` mixing with two fixed-chamber LIFO stacks (`2 × 12 × 256` = `12.0 KiB` BF16/token) addressed by an explicit FP32 pointer distribution `α ∈ Δ^12` with occupancy-corrected writes (`0` empty-chamber shrinkage, `0` deep-chamber interpolation until uncovered by `POP`). Only Top-of-Stack enters Latch Cross-Attention and the `32`-expert `d_expert = 240` (`top-3`, `15×16` TC-aligned) Micro-MoE, keeping a fixed **`12.0 MiB`** KV cache at `T = 2,048`.

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `24,681,352` (`47.08 MiB` BF16 — matches `Trapdoor-24M`'s `24.83M`) |
| **Dual-Stack working state / token** | `2` stacks × `12` chambers × `256` dims (`12.0 KiB` BF16 + `96 B` FP32 pointers) |
| **Top-of-Stack Micro-MoE** | `E = 32` routed, `S = 0` shared, `d_expert = 240` (`15×16` TC-aligned), `top_k = 3` (`720` active width) |
| **Op temperature & cooldown STE** | Persistent `op_tau: 1.0 → 0.25` over `0 → stable_end_tokens` + `ste_ops_active=True` in cooldown |
| **Native depth triple** | `(8, 12, 16)` (`R = 12` primary eval, deep-only grad checkpointing at `R = 16`) |
| **KV cache (`B = 1, T = 2,048`, BF16)** | **`12.0 MiB`** fixed (`R = 0` exact prompt prefill) |
| **Zero-training kill-switches** | `stack_mode="flat_register"`, `stack_mode="fifo_corrupt"`, `stack_mode="max_depth_2"` |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params, deep-chamber shielding, occupancy-corrected
#    empty-chamber writes, tau annealing & resume, MuonAdamW hygiene, BPTT & load-count parity)
.venv/bin/python -m scripts.check_nautilus24

# 2. Unit & training recovery test suite (CPU-safe)
.venv/bin/pytest -v models/nautilus24/tests/

# 3. GPU preflight gate (exact pilot flags, BF16 kill-switches, R=8/12/16 + 20x R=16 <= 12 GiB VRAM, isolation & cached decode)
uv run hula-q submit queues/nautilus24_preflight.yaml

# 4. 100M Nautilus-24M pretraining pilot (BF16 Muon, pretrain_v2 progressive depth, mb=2)
uv run hula-q submit queues/nautilus24_pilot_100m.yaml
```
