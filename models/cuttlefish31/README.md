# Cuttlefish-31M (`cuttlefish31`)

> **The short version:** Cuttlefish-31M is a **31,230,772-parameter** (`59.57 MiB` BF16) **Prompt-Compiled Fast-Weight Operator Loop**. It adds a 2nd untied Sync block (`[Sync_A, Sync_B, Sync_A, Sync_B]` + paired `SyncAnchor`s, preserving the fixed `12.0 MiB` BF16 KV cache at `T = 2,048`) and replaces Gear B with `4` token-private **`64×64` FP32 fast-weight transition matrices `M₀..M₃`** (`64.0 KiB` FP32/token transient). Each cycle compiles rank-2 strictly contractive two-sided damped Householder updates `M ← (I - 2β u uᵀ) M (I - 2β v vᵀ)` (`‖M‖_op ≤ 1` for all `C → ∞`), executes 2-step transitive composition `M (M z₀)` via sequential matvecs, and refines the 4 lanes via a `2,048`-wide Post-Operator SwiGLU with mandatory Gear B activation checkpointing.

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `31,230,772` (`59.57 MiB` BF16 — `Trapdoor-24M` + 2nd untied Sync/Anchor + `3,937,804` Fast-Op Gear) |
| **Fast-weight working state / token** | `4 × 64 × 64` FP32 matrices (`64.0 KiB` FP32/token transient, discarded at Coda exit) |
| **Operator update law** | Rank-2 two-sided damped Householder `M ← (I - 2β u uᵀ) M (I - 2β v vᵀ)` (`‖M‖_op ≤ 1` strictly) |
| **Native depth triple** | `(6, 9, 12)` (`C = 9` primary eval, Gear B checkpointing always on + full-cycle ckpt at `C = 12`) |
| **KV cache (`B = 1, T = 2,048`, BF16)** | **`12.0 MiB`** fixed (`C = 0` exact prompt prefill) |
| **Telemetry** | `op_mean_beta`, `op_frob_dist_from_id`, `op_offdiag_energy_frac`, `op_spec_norm_max` |
| **Zero-training kill-switches** | `op_mode="diagonal"`, `op_mode="freeze_c1"`, `op_mode="no_square"` |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params, 2x untied Sync alternation, strict ||M||_op <= 1
#    Householder contraction over 30 cycles, BF16 autocast, MuonAdamW hygiene, Gear-B ckpt & kill-switches)
.venv/bin/python -m scripts.check_cuttlefish31

# 2. Unit & training recovery test suite (CPU-safe)
.venv/bin/pytest -v models/cuttlefish31/tests/

# 3. GPU preflight gate (exact pilot flags, BF16 & custom kernel parity, 20x 65K C12 <= 12 GiB VRAM, decode)
uv run hula-q submit queues/cuttlefish31_preflight.yaml

# 4. 100M Cuttlefish-31M pretraining pilot (BF16 Muon, pretrain_v2 progressive depth, mb=2 + Gear B ckpt)
uv run hula-q submit queues/cuttlefish31_pilot_100m.yaml
```
