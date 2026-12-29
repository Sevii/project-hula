# Weaver-29M (`weaver29`)

> **The short version:** Weaver-29M is a **28,344,556-parameter** (`54.06 MiB` BF16; `28,606,700` with optional Stage-2 CTC bridge) Snap-to-Grid **Lookup-Free FSQ Discrete Micro-Opcode Loop**. Every recurrent cycle alternates `Trapdoor-24M`'s 4-lane Sinkhorn `mHC` + `32+1` Micro-MoE fetch (Gear A) with an **8-group 4-level Finite Scalar Quantizer** (`8` discrete symbolic bytes per cycle via STE, `0` codebook collapse), appending cached `(k_c, v_c)` entries onto an internal **Micro-Opcode Tape** read via 4-head cross-attention and fused through a `d_ff = 1,920` SwiGLU — targeting `6–10` hop float-drift suppression with a fixed **`12.0 MiB`** KV cache at `T = 2,048`.

Full design & plan: **[docs/model_concepts/next_gen_20_40m_looping_concepts.md](../../docs/model_concepts/next_gen_20_40m_looping_concepts.md)** · **[plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md)**

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters (pretrain)** | `28,344,556` (`54.06 MiB` BF16 — `use_ctc_bridge=False`, zero dead params) |
| **Exact parameters (Stage-2 CTC / X-Ray)** | `28,606,700` (`54.56 MiB` BF16 — `use_ctc_bridge=True`) |
| **Discrete FSQ micro-opcodes / cycle** | `8` groups × `4` channels × `4` levels `{-1.5, -0.5, +0.5, +1.5}` = `8` bytes (`256` codes/group) |
| **Tape Reader optimization** | `(k_c, v_c)` projected **once** per emitted step (`~6×` lower tape VRAM/compute vs. full re-projection) |
| **KV cache (`B = 1, T = 2,048`, BF16)** | **`12.0 MiB`** fixed (`R = 0` exact prompt prefill) |
| **Blackwell `sm_120` kernels reused** | `trapdoor_sinkhorn`, `trapdoor_mhc_scatter_combine`, `trapdoor_mhc_mix_writeback`, `trapdoor_moe_decode` |
| **Zero-training kill-switches** | `fsq_mode="continuous_bypass"` (disables discrete rounding), `fsq_mode="corrupt_tape_step"` (faithfulness audit) |

---

## Quickstart Commands

```bash
# 1. CPU reference & invariant check (exact params w/ & w/o CTC, exact 4-level FSQ grid & STE grads,
#    byte packing, MuonAdamW hygiene, cached decode parity, BPTT checkpointing & load-count parity)
.venv/bin/python -m scripts.check_weaver29

# 2. Unit & training recovery test suite (CPU-safe)
.venv/bin/pytest -v models/weaver29/tests/

# 3. GPU preflight gate (pilot --pretrain-v2 flags, FSQ STE & custom kernel parity, 20x C12 <=12 GiB VRAM, isolation & decode)
uv run hula-q submit queues/weaver29_preflight.yaml

# 4. 100M Weaver-29M pretraining pilot (BF16 Muon, pretrain_v2 progressive depth, custom sm_120 kernels)
uv run hula-q submit queues/weaver29_pilot_100m.yaml
```
