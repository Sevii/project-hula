# Chameleon-38M (`chameleon38`)

> **The short version:** Chameleon-38M is a **38,272,154-parameter** (`73.00 MiB` BF16) continuous-depth Chebyshev Weight-Manifold Network that pairs an untied 4-Sync [Mantis-50M](../mantis50/) front end (`12.0 MiB` fixed BF16 KV cache @ `T = 2,048`) with **`K = 6` mutually orthogonal Chebyshev basis blocks** (`36.38 MiB` BF16 — fits within the RTX 5070 Ti's `48 MiB` L2 cache capacity; actual L2 residency to be confirmed via GPU profiling) and Mantis-Turbo `CompareLanes`. Rather than tying a single static matrix across every step, virtual layer `l ∈ {0..L-1}` synthesizes its own depth-specialized dense weights `W(τ_l) = Σ_k c_k(τ_l) W^(k)` (`||c(τ_l)||_2 == 1`) with full-step ODE scaling `Δτ = min(1, 9/L)` and automatic fixed-`L` pre-materialization for zero-synthesis-overhead `B = 1` decode.

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `38,272,154` (`73.00 MiB` BF16) |
| **Chebyshev basis bank (`K = 6`)** | `19,070,976` (`36.38 MiB` BF16 — `< 76%` of RTX 5070 Ti `48 MiB` L2 capacity; hardware residency TBD) |
| **Single materialized virtual layer** | `3,178,496` (`6.06 MiB` BF16 — `72.77 MiB` pre-materialized at `L = 12`) |
| **Burrow Norms** | `1` shared set (`attn_norm`, `mlp_norm`, `q_norm`: `1,088` params; avoids signed Chebyshev norm flips) |
| **Gear B (`CompareLanes`)** | `819,272` (`rank = 32` peer attention + signed gated lane writeback) |
| **KV cache (`B = 1, T = 2,048`, BF16)** | **`12.0 MiB`** fixed (`R = 0` exact prompt prefill) |
| **Sparse MoE dispatches** | **`0`** (100% dense Tensor-Core GEMMs) |
| **Zero-training kill-switches** | `cheb_mode="freeze_tau_mid"` (exact iso-FLOP pure weight-tied looped control), `cheb_mode="reverse_tau"`, `cheb_mode="basis0_only"`, `ode_scale=False` |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params, QR orthogonality, equal-variance synthesis,
#    cached/materialized parity, BPTT checkpointing, kill-switches, MuonAdamW step-0 grads)
.venv/bin/python -m scripts.check_chameleon38

# 2. Unit & training recovery test suite (CPU-safe)
.venv/bin/pytest -v models/chameleon38/tests/

# 3. GPU preflight gate (--pretrain-v2 pilot config, BF16 parity, 20x 65K L12 <=12 GiB VRAM, isolation & decode)
uv run hula-q submit queues/chameleon38_preflight.yaml

# 4. 100M Chameleon-38M pretraining pilot (BF16 Muon, pretrain_v2 progressive L6->6/9->6/9/12)
uv run hula-q submit queues/chameleon38_pilot_100m.yaml
```
