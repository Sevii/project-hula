# Firefly-27M (`firefly27`)

> **The short version:** Firefly-27M is a **27,144,888-parameter** (`51.77 MiB` BF16) **Kuramoto Phase-Synchronized Unitary Oscillator Loop**. It pairs the `512` channels of each of Trapdoor-24M's 4 `mHC` lanes into `256` 2D oscillators with evolving FP32 phase angles `Θ ∈ (-π, π]`, couples all `1,024` oscillators via an exact `O(n_osc × 32)` trigonometric rank-32 Kuramoto network, applies strictly unitary `2×2` planar rotations (`‖L_rot‖₂ = ‖L‖₂`), and injects dynamic phase rotations into the **50% Content-NoPE query/key dimensions** so standard FlashAttention/SDPA computes phase-modulated content attention `∑ r_q r_k cos(α_q - α_k + φ_q - φ_k)` at **zero extra KV cache bytes** (`12.0 MiB` fixed at `T = 2,048`).

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `27,144,888` (`51.77 MiB` BF16 — `Trapdoor-24M` donor + `2,311,184` Kuramoto oscillator params) |
| **Oscillator working state / token** | `4` lanes × `512` dims + `4 × 256` FP32 phases (`8.0 KiB`/token transient with BF16 lanes, `12.0 KiB`/token with FP32 lanes) |
| **Kuramoto coupling & SwiGLU** | Rank-`32` all-to-all trigonometric coupling (`A_osc, B_osc, G_lane`) + unitary `2×2` rotation + `d_ff_phase = 1,024` SwiGLU |
| **Native depth triple** | `(6, 9, 12)` (`C = 9` primary eval, deep-only grad checkpointing at `C = 12`; OOD stretch eval to `C = 18, 24, 30`) |
| **KV cache (`B = 1, T = 2,048`, BF16)** | **`12.0 MiB`** fixed (`C = 0` exact prompt prefill with static `φ_k` rotated into `K_mem[..., 32:64]`) |
| **Telemetry** | Kuramoto order parameter `r_sync_coh ∈ [0, 1]`, `kuramoto_cross_lane_coh`, `kuramoto_mean_abs_dtheta` |
| **Zero-training kill-switches** | `phase_mode="zero_nope_phase"`, `phase_mode="uncoupled"`, `phase_mode="scramble_theta"` |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params, strict unitarity, exact rank-32 Kuramoto trig
#    identity, NoPE phase-dot-product identity, BF16 autocast, MuonAdamW hygiene, BPTT & kill-switches)
.venv/bin/python -m scripts.check_firefly27

# 2. Unit & training recovery test suite (CPU-safe)
.venv/bin/pytest -v models/firefly27/tests/

# 3. GPU preflight gate (exact pilot flags, BF16 & custom kernel parity, 20x 65K C12 <= 12 GiB VRAM, decode)
uv run hula-q submit queues/firefly27_preflight.yaml

# 4. 100M Firefly-27M pretraining pilot (nextgen_1b_v1, BF16 Muon, pretrain_v2 progressive depth, mb=2, custom kernels)
uv run hula-q submit queues/firefly27_pilot_100m.yaml
```
