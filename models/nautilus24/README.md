# Nautilus-24M (`nautilus24`)

> **The short version:** Nautilus-24M is a **24,681,352-parameter** (`47.08 MiB` BF16 — `-0.61%` parameter-matched to `Trapdoor-24M`) **Chambered Dual-Stack Pushdown Burrow**. It replaces unordered 4-lane Sinkhorn `mHC` mixing with two fixed-chamber LIFO stacks (`2 × 12 × 256` = `12.0 KiB` BF16/token) addressed by an explicit FP32 pointer distribution `α ∈ Δ^12` with occupancy-corrected writes (`0` empty-chamber shrinkage, `0` deep-chamber interpolation until uncovered by `POP`). Only Top-of-Stack enters Latch Cross-Attention and the `32`-expert `d_expert = 240` (`top-3`, `15×16` TC-aligned) Micro-MoE, keeping a fixed **`12.0 MiB`** KV cache at `T = 2,048`.

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)** · **[1B Results (Pretrain, SFT & RL)](RESULTS.md)** · **[800M Cooldown STE Postmortem](COOLDOWN_STE_POSTMORTEM.md)**

---

## 1B Pretraining & 800M Cooldown Fix (`nautilus24_nextgen1b_1b_noste_v1`)

The first 1B pretrain (`nautilus24_nextgen1b_1b_v1`) suffered a **`+1.93 nat` loss shock** and an **`8.90 × 10⁸`** gradient explosion at `800M` tokens when `cooldown_ste_ops=True` snapped soft stack ops (`op_tau = 0.25`) to hard one-hot STE under `C = 16` BPTT, killing Expert 27 and collapsing the dual-stack to `0–1` chambers. Setting **`cooldown_ste_ops = False`** by default and branching `800M → 1B` cleanly from `ckpt_stable.pt` (`nautilus24_nextgen1b_1b_noste_v1`) eliminated the shock (`max grad_norm = 1.14`, `0/309` dead-expert steps), cut final 1B EMA val loss from `1.9330` to **`1.8739` (`−0.0590` nats)**, restored full multi-chamber LIFO reliance (`flat_register = +0.7783`, `max_depth_2 = +0.1133`, `fifo_corrupt = +0.0213`), and lifted 600-pair Lua execution accuracy from `24.33%` to **`30.17%`** (`−5.50pp` causal drop under `flat_register`). See **[COOLDOWN_STE_POSTMORTEM.md](COOLDOWN_STE_POSTMORTEM.md)** for full diagnostics, tables, and checkpoint provenance.

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `24,681,352` (`47.08 MiB` BF16 — matches `Trapdoor-24M`'s `24.83M`) |
| **Dual-Stack working state / token** | `2` stacks × `12` chambers × `256` dims (`12.0 KiB` BF16 + `96 B` FP32 pointers) |
| **Top-of-Stack Micro-MoE** | `E = 32` routed, `S = 0` shared, `d_expert = 240` (`15×16` TC-aligned), `top_k = 3` (`720` active width) |
| **Op temperature & cooldown** | Persistent `op_tau: 1.0 → 0.25` over `0 → stable_end_tokens`; soft ops kept through cooldown (`cooldown_ste_ops=False` default; opt-in `--cooldown-ste-ops`) |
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
