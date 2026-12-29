# Termite-35M (`termite35`)

> **The short version:** Termite-35M is a **35,243,792-parameter** (`67.22 MiB` BF16) **`4×4` Toroidal Cellular Automaton** with **`2,048` dimensions of spatial working memory per token** (`16` autonomous `128`-dim cells) and **zero MoE router overhead**. Eight Perimeter Sensory Cells (`0..7`) read `(K_mem, V_mem)` in one standard `8Q / 4KV` FlashAttention call (with `Q_sense_norm` + 50% Partial RoPE), while eight **Dark Interior Cells (`8..15`)** stay 100% shielded from direct prompt attention and interact purely through local `(N, S, E, W)` rank-32 spatial wave propagation. Odd/Even cell-pinned SwiGLU specialists (`27.00 MiB` BF16 total, L2-resident on RTX 5070 Ti) execute as 100% coalesced `torch.bmm` calls with a fixed **`12.0 MiB`** KV cache at `T = 2,048`.

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `35,243,792` (`67.22 MiB` BF16) |
| **Spatial working state / token** | `4×4` torus (`16 × 128 = 2,048` dims = `4.0 KiB` BF16/token) |
| **Sensory / Dark cells** | `8` Perimeter Sensory (`8Q` heads) + `8` Prompt-Shielded Dark Interior |
| **Odd / Even cell-pinned specialists** | `2 × 16 × SwiGLU(128 → 1152 → 128)` (`14,155,776` params = `27.00 MiB` BF16, L2-resident) |
| **KV cache (`B = 1, T = 2,048`, BF16)** | **`12.0 MiB`** fixed (`R = 0` exact prompt prefill) |
| **Sparse MoE dispatches** | **`0`** (100% coalesced `torch.bmm`) |
| **Zero-training kill-switches** | `torus_mode="sever_channels"`, `torus_mode="mean_field_collapse"`, `torus_mode="zero_dark_cells"` |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params, dark-cell shielding, periodic torus topology,
#    MuonAdamW 3D per-cell orthogonalization, cached parity, BPTT checkpointing & kill-switches)
.venv/bin/python -m scripts.check_termite35

# 2. Unit & training recovery test suite (CPU-safe)
.venv/bin/pytest -v models/termite35/tests/

# 3. GPU preflight gate (BF16 kill-switches, R=6/9/12 peak VRAM, isolation & cached decode)
uv run hula-q submit queues/termite35_preflight.yaml

# 4. 100M Termite-35M pretraining pilot (BF16 Muon, pretrain_v2 progressive depth, mb=2)
uv run hula-q submit queues/termite35_pilot_100m.yaml
```
