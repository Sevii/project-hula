# Scorpion-32M (`scorpion32`)

> **The short version:** Scorpion-32M is a **32,191,977-parameter** (`61.40 MiB` BF16) **Adversarial Thesis–Antithesis ("Devil's Advocate") Loop**. Every cycle pairs a **Thesis branch (`h⁺`, 32+1 top-2 Micro-MoE)** with an **Antithesis / Skeptic branch (`h⁻`, 16-expert top-1 Micro-MoE)** whose Latch cross-attention query has the current provisional top-1 belief direction **algebraically projected out** (`u_orth = u_pos - (u_pos · v_belief) v_belief`). A **Referee Reconciliation Gate** merges `(u_pos, u_neg)` and emits `conflict_logit`, supervised via BCE on all `role == 2` answer tokens plus answer-only `Attn_neg` edit-span discovery loss on lockstep counterfactual twin domains (`prontoqa`, `lua_exec_pairs`, `reading_twins`), keeping a fixed **`12.0 MiB`** BF16 KV cache at `T = 2,048`.

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `32,191,977` (`61.40 MiB` BF16 — `Trapdoor-24M` Thesis + `6,833,216` Skeptic + `525,057` Referee) |
| **Thesis / Skeptic MoEs** | Thesis `32+1` top-2 (`d_expert=256`) + Skeptic `16+0` top-1 (`d_expert=256`), dual zero-centered load balancing |
| **Auxiliary pretraining supervision** | `0.05` Conflict BCE strictly on `role == 2` answer tokens + `0.05` answer-only `Attn_neg` edit-span loss on twins |
| **Native depth triple** | `(6, 9, 12)` (`C = 9` primary eval, deep-only grad checkpointing at `C = 12`) |
| **KV cache (`B = 1, T = 2,048`, BF16)** | **`12.0 MiB`** fixed (`C = 0` exact prompt prefill) |
| **Telemetry** | `thesis_gate_mean`, `skeptic_veto_rate`, `conflict_prob_mean`, `skeptic_mean_switch_rate` |
| **Zero-training kill-switches** | `skeptic_mode="off"`, `skeptic_mode="echo_chamber"`, `skeptic_mode="always_veto"` |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params, exact orthogonal belief projection, conflict BCE
#    & twin edit-span supervision, BF16 autocast, dual-MoE load balancing, BPTT & kill-switches)
.venv/bin/python -m scripts.check_scorpion32

# 2. Unit & training recovery test suite (CPU-safe)
.venv/bin/pytest -v models/scorpion32/tests/

# 3. GPU preflight gate (exact pilot flags, BF16 & custom kernel parity, 20x 65K C12 <= 12 GiB VRAM, decode)
uv run hula-q submit queues/scorpion32_preflight.yaml

# 4. 100M Scorpion-32M pretraining pilot (BF16 Muon, pretrain_v2 progressive depth, mb=2, custom kernels)
uv run hula-q submit queues/scorpion32_pilot_100m.yaml
```
